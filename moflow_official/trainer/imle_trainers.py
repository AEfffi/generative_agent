
import os
import copy
import json
import pickle
from time import perf_counter
import numpy as np 

from glob import glob
from pathlib import Path

import torch
import torch.nn as nn

from einops import rearrange

from accelerate import Accelerator
from ema_pytorch import EMA

from tqdm.auto import tqdm

from utils.utils import set_random_seed
from utils.normalization import unnormalize_min_max, unnormalize_sqrt

from .denoising_model_trainers import (
    exists,
    default,
    cycle,
    build_optimizer,
    build_scheduler,
    checkpoint_file_for_mode,
    optimizer_steps_per_epoch,
    move_batch_to_device,
    resolve_agent_masks,
    resolve_prediction_mask,
    resolve_future_valid_mask,
    resolve_scene_ids,
    update_seen_scene_ids,
    cache_config_value,
    strict_jade_checkpoint_value,
    strict_jade_avg_checkpoint_value,
    compute_masked_ade_fde,
    compute_masked_jade_jfde,
    compute_masked_avar_fvar,
    compute_masked_masd,
    compute_joint_scene_diagnostics,
    evaluation_horizon_frames,
)


class IMLETrainer(object):
    def __init__(
        self,
		cfg,
		imle_generator, 
		train_loader, 
		test_loader, 
        val_loader=None,
		tb_log=None,
		logger=None,
        gradient_accumulate_every=1,
		ema_decay=0.995,
		ema_update_every=1,
        save_samples=False,
        max_saved_sample_batches=None,
        *awgs, **kwargs
    ):
        super().__init__()

        # init
        self.cfg = cfg
        self.imle_model = imle_generator
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.val_loader = default(val_loader, test_loader)
        self.tb_log = tb_log
        self.logger = logger

        self.gradient_accumulate_every = gradient_accumulate_every
        self.ema_decay = ema_decay
        self.ema_update_every = ema_update_every
        
        # config fields
        self.save_dir = Path(cfg.cfg_dir)

        # sampling and training hyperparameters
        self.steps_per_epoch = optimizer_steps_per_epoch(
            len(train_loader), gradient_accumulate_every
        )
        self.save_and_sample_every = cfg.checkpt_freq * self.steps_per_epoch
        self.gradient_accumulate_every = gradient_accumulate_every
        self.train_num_steps = cfg.OPTIMIZATION.NUM_EPOCHS * self.steps_per_epoch
        # Opt-in (MoFlow v2): validate, test and save under 'model' the EMA
        # weights; the online weights go to 'raw_model' for resuming.
        self.use_ema_eval = bool(cfg.get('use_ema_eval', False))

        self.save_samples = save_samples
        if max_saved_sample_batches is not None and max_saved_sample_batches < 0:
            raise ValueError("max_saved_sample_batches must be >= 0 or None")
        self.max_saved_sample_batches = max_saved_sample_batches

        assert self.cfg.latent_tau == 0
        
        # accelerator
        self.accelerator = Accelerator(
            split_batches = True,
            mixed_precision = 'no'
        )

        # EMA model
        if self.accelerator.is_main_process:
            self.ema = EMA(imle_generator, beta=ema_decay, update_every=ema_update_every)
            self.ema.to(self.device)

        # optimizer
        self.opt = build_optimizer(self.imle_model, self.cfg.OPTIMIZATION)
        self.scheduler = build_scheduler(self.opt, self.cfg.OPTIMIZATION, self.steps_per_epoch)

        # prepare model, dataloader, optimizer with accelerator
        self.imle_model, self.opt = self.accelerator.prepare(self.imle_model, self.opt)

        # datasets and dataloaders
        train_dl_ = self.accelerator.prepare(train_loader)
        self.train_loader = train_dl_
        self.dl = cycle(train_dl_)

        self.test_loader = self.accelerator.prepare(test_loader)

        val_loader = default(val_loader, test_loader)
        self.val_loader = self.accelerator.prepare(val_loader)

        # set counters and training states
        self.step = 0
        self.best_strict_jade_min = float('inf')
        self.best_strict_jade_avg = float('inf')

        if self.cfg.get('data_norm', None) == 'sqrt':
            self.sqrt_a_ = torch.tensor([self.cfg.sqrt_x_a, self.cfg.sqrt_y_a], device=self.device)
            self.sqrt_b_ = torch.tensor([self.cfg.sqrt_x_b, self.cfg.sqrt_y_b], device=self.device)

        # print the number of model parameters
        self.print_model_params(self.imle_model, 'Stage Two Model')

    def print_model_params(self, model: nn.Module, name: str):
        total_num = sum(p.numel() for p in model.parameters())
        trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.logger.info(f"[{name}] Trainable/Total: {trainable_num}/{total_num}")

    @property
    def device(self):
        return self.cfg.device

    def _checkpoint_weights(self):
        """'model' holds the evaluated weights, 'raw_model' the online ones."""
        online = self.accelerator.get_state_dict(self.imle_model)
        if not getattr(self, 'use_ema_eval', False):
            return {'model': online}
        return {'model': self.ema.ema_model.state_dict(), 'raw_model': online}

    def save_ckpt(self, ckpt_name):
        if not self.accelerator.is_local_main_process:
            return
        data = {
            'step': self.step,
            **self._checkpoint_weights(),
            'opt': self.opt.state_dict(),
            'ema': self.ema.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'scaler': self.accelerator.scaler.state_dict() if exists(self.accelerator.scaler) else None,
        }
        torch.save(data, os.path.join(self.cfg.model_dir, f'{ckpt_name}.pt'))

    def save_last_ckpt(self):
        data = {
            'step': self.step,
            **self._checkpoint_weights(),
            'opt': self.opt.state_dict(),
            'ema': self.ema.state_dict(),
            'scheduler': self.scheduler.state_dict(),
        }
        torch.save(data, os.path.join(self.cfg.model_dir, 'checkpoint_last.pt'))
    
    def load(self, ckpt_name):
        data = torch.load(os.path.join(self.cfg.model_dir, f'{ckpt_name}.pt'), map_location=self.device, weights_only=True)

        model = self.accelerator.unwrap_model(self.imle_model)
        # Resume from the online weights when the EMA weights sit in 'model'.
        model.load_state_dict(data.get('raw_model', data['model']))

        self.step = data['step']
        self.opt.load_state_dict(data['opt'])
        if self.accelerator.is_main_process:
            # pass
            self.ema.load_state_dict(data["ema"])

        if 'version' in data:
            print(f"loading from version {data['version']}")

        if exists(self.accelerator.scaler) and exists(data['scaler']):
            self.accelerator.scaler.load_state_dict(data['scaler'])

    def train(self):
        """
        Training loop
        """

        # init
        accelerator = self.accelerator
        self.logger.info('training start')
        iter_per_epoch = self.train_num_steps // self.cfg.OPTIMIZATION.NUM_EPOCHS

        with tqdm(initial = self.step, total = self.train_num_steps, disable = not accelerator.is_main_process) as pbar:
            while self.step < self.train_num_steps:
                # init per-iteration variables
                total_loss = 0.
                self.imle_model.train()
                self.ema.ema_model.train()

                for _ in range(self.gradient_accumulate_every):
                    data = move_batch_to_device(next(self.dl), self.device)

                    if self.cfg.get('perturb_ctx', 0.0):
                        # used in SDD dataset
                        bs = data['past_traj'].shape[0]
                        scale_ = torch.randn((bs), device=self.device) * self.cfg.perturb_ctx + 1
                        data['past_traj_original_scale'] = data['past_traj_original_scale'] * scale_[:, None, None, None]

                    # compute the loss
                    with self.accelerator.autocast():
                        loss, loss_chamfer, loss_gt = self.imle_model(data)
                        loss_collision = getattr(
                            self.accelerator.unwrap_model(self.imle_model),
                            'last_collision_loss',
                            None,
                        )
                        if loss_collision is None:
                            loss_collision = loss.detach().new_zeros(())
                        loss = loss / self.gradient_accumulate_every
                        total_loss += loss.item()

                    self.accelerator.backward(loss)

                    # log to tensorboard
                    if self.tb_log is not None:
                        self.tb_log.add_scalar('train/loss_total', loss.item(), self.step)
                        self.tb_log.add_scalar('train/loss_chamfer', loss_chamfer.item(), self.step)
                        self.tb_log.add_scalar('train/loss_gt', loss_gt.item(), self.step)
                        self.tb_log.add_scalar(
                            'train/loss_collision',
                            loss_collision.item(),
                            self.step,
                        )
                        self.tb_log.add_scalar('train/learning_rate', self.opt.param_groups[0]["lr"], self.step)
                    
                pbar.set_description(
                    f'total loss: {total_loss:.4f}, '
                    f'chamfer loss: {loss_chamfer.item():.4f}, '
                    f'gt loss: {loss_gt.item():.4f}, '
                    f'collision loss: {loss_collision.item():.4f}, '
                    f'lr: {self.opt.param_groups[0]["lr"]:.6f}'
                )

                accelerator.wait_for_everyone()
                accelerator.clip_grad_norm_(self.imle_model.parameters(), self.cfg.OPTIMIZATION.GRAD_NORM_CLIP)

                self.opt.step()
                self.opt.zero_grad()

                accelerator.wait_for_everyone()

                if accelerator.is_main_process:
                    self.ema.update()
                    # checkpt test and save the best validation model
                    if (self.step + 1) >= self.save_and_sample_every and (self.step + 1) % self.save_and_sample_every == 0:
                        (
                            fut_traj_gt,
                            performance,
                            num_strict_target_slots,
                        ) = self.eval_dataloader(
                            testing_mode=False, training_err_check=False
                        )

                        # update the best model
                        current_strict_jade = strict_jade_checkpoint_value(
                            performance, horizon_index=-1
                        )
                        if current_strict_jade < self.best_strict_jade_min:
                            self.best_strict_jade_min = current_strict_jade
                            self.logger.info(
                                'Current best strict JADE_MIN: '
                                f'{self.best_strict_jade_min}'
                            )
                            self.save_ckpt('checkpoint_best')

                        # Zweites Kriterium: erwarteter Fehler eines Samples (wie SPDiff).
                        current_strict_jade_avg = strict_jade_avg_checkpoint_value(
                            performance, horizon_index=-1
                        )
                        if current_strict_jade_avg < self.best_strict_jade_avg:
                            self.best_strict_jade_avg = current_strict_jade_avg
                            self.logger.info(
                                'Current best strict JADE_AVG: '
                                f'{self.best_strict_jade_avg}'
                            )
                            self.save_ckpt('checkpoint_best_avg')

                        # save the model and remove the old models
                        cur_epoch = self.step // iter_per_epoch

                        ckpt_list = glob(os.path.join(self.cfg.model_dir, 'checkpoint_epoch_*.pt*'))
                        ckpt_list.sort(key=os.path.getmtime)

                        if ckpt_list.__len__() >= self.cfg.max_num_ckpts:
                            for cur_file_idx in range(0, len(ckpt_list) - self.cfg.max_num_ckpts + 1):
                                os.remove(ckpt_list[cur_file_idx])

                        self.save_ckpt('checkpoint_epoch_%d' % cur_epoch)

                self.step += 1
                pbar.update(1)
                self.scheduler.step() 

                # end of one training iteration
            # end of training loop

        self.save_last_ckpt()

        self.logger.info('training complete')

    def compute_ADE_FDE(self, distances, end_frame, target_mask=None):
        '''
        Helper function to compute ADE and FDE
        distances: [B, k_preds, A, future_frames]
        ade_frames: int
        fde_frame: int
        '''
        return compute_masked_ade_fde(distances, end_frame, target_mask)
    
    def compute_JADE_JFDE(self, distances, end_frame, target_mask=None):
        '''
        Helper function to compute JADE and JFDE
        distances: [B, k_preds, A, future_frames]
        ade_frames: int
        fde_frame: int
        '''
        return compute_masked_jade_jfde(distances, end_frame, target_mask)

    def compute_avar_fvar(self, pred_trajs, end_frame, target_mask=None):
        '''
        Helper function to compute AVar and FVar
        predictions: [B, k_preds, A, future_frames, dim]
        ade_frames: int
        fde_frame: int
        '''
        return compute_masked_avar_fvar(pred_trajs, end_frame, target_mask)

    def compute_MASD(self, pred_trajs, end_frame, target_mask=None):
        '''
        Helper function to compute MASD
        predictions: [B,k_preds,A,future_frames,dim]
        ade_frames: int
        fde_frame: int
        '''
        return compute_masked_masd(pred_trajs, end_frame, target_mask)


    @torch.no_grad()
    def test(self, mode, eval_on_train=False):
        # init
        self.logger.info(f'testing start with the {mode} ckpt')

        set_random_seed(42)

        ckpt_states = torch.load(
            os.path.join(self.cfg.model_dir, checkpoint_file_for_mode(mode)),
            map_location=self.device,
            weights_only=True,
        )

        self.imle_model = self.accelerator.unwrap_model(self.imle_model)
        self.imle_model.load_state_dict(ckpt_states['model'])
        if self.accelerator.is_main_process:
            self.ema.load_state_dict(ckpt_states["ema"])
  
        # testing_mode=False, training_err_check=False
        if eval_on_train:
            fut_traj_gt, _, _ = self.eval_dataloader(training_err_check=True)
        else:
            fut_traj_gt, _, _ = self.eval_dataloader(testing_mode=True)
        self.logger.info(f'testing complete with the {mode} ckpt')


    def sample_from_imle(self, data):
        """
        Return the samples from denoising model in normal scale
        """

        # The EMA copy is evaluated only with use_ema_eval (MoFlow v2).
        generator = self.ema.ema_model if getattr(self, 'use_ema_eval', False) else self.imle_model
        pred_traj = generator(data, num_to_gen=1)
        pred_traj = pred_traj.squeeze(1)

        expected_agents = data['past_traj'].shape[1]
        if pred_traj.shape[2] != expected_agents:
            raise ValueError(
                f"model returned A={pred_traj.shape[2]}, batch contains A={expected_agents}"
            )
        if pred_traj.shape[-1] % self.cfg.future_frames:
            raise ValueError(
                "model output dimension must be divisible by future_frames, got "
                f"{pred_traj.shape[-1]} and {self.cfg.future_frames}"
            )

        pred_traj = rearrange(
            pred_traj, 'b k a (f d) -> b k a f d',
            f=self.cfg.future_frames,
        )[..., 0:2]

        if self.cfg.get('data_norm', None) == 'min_max':
            pred_traj = unnormalize_min_max(pred_traj, self.cfg.fut_traj_min, self.cfg.fut_traj_max, -1, 1) 
        elif self.cfg.get('data_norm', None) == 'sqrt':
            pred_traj = unnormalize_sqrt(pred_traj, self.sqrt_a_, self.sqrt_b_)

        context_mask, target_mask = resolve_agent_masks(
            data, data['past_traj']
        )
        prediction_mask = resolve_prediction_mask(
            data,
            data['past_traj'],
            context_mask=context_mask,
            target_mask=target_mask,
        )
        pred_traj = pred_traj.masked_fill(
            ~prediction_mask[:, None, :, None, None], 0
        )

        return pred_traj
    

    def save_latent_states(self, y_pred_data_ls, x_data_ls, file_name):
        self.logger.info("Begin to save the denoising samples...")

        if self.cfg.dataset == 'juelich':
            required_keys = [
                'past_traj',
                'fut_traj',
                'past_traj_original_scale',
                'fut_traj_original_scale',
                'fut_traj_vel',
            ]
            metadata_keys = [
                'context_mask',
                'prediction_mask',
                'target_mask',
                'past_valid_mask',
                'future_valid_mask',
                'agent_ids',
                'scene_id',
                'start_frame',
            ]
        else:
            raise NotImplementedError(f'Dataset [{self.cfg.dataset}] is not implemented yet.')

        missing = [
            key for key in required_keys
            if any(key not in x_data for x_data in x_data_ls)
        ]
        if missing:
            raise KeyError(f"cannot save cache; batch is missing fields: {missing}")
        keys_to_save = required_keys + [
            key for key in metadata_keys
            if all(key in x_data for x_data in x_data_ls)
        ]
        has_masks = any(
            key in x_data_ls[0] for key in ('context_mask', 'target_mask')
        )
        if has_masks and 'scene_id' not in keys_to_save:
            raise ValueError("masked caches require a stable scene_id")
        cache_scene_ids = set()
        for y_pred_data, x_data in zip(y_pred_data_ls, x_data_ls):
            context_mask, target_mask = resolve_agent_masks(
                x_data, x_data['fut_traj_original_scale']
            )
            prediction_mask = resolve_prediction_mask(
                x_data,
                x_data['fut_traj_original_scale'],
                context_mask=context_mask,
                target_mask=target_mask,
            )
            resolve_future_valid_mask(
                x_data,
                x_data['fut_traj_original_scale'],
                prediction_mask,
                target_mask,
            )
            scene_ids = resolve_scene_ids(x_data, len(y_pred_data))
            update_seen_scene_ids(scene_ids, cache_scene_ids)

        states_to_save = {k: [] for k in keys_to_save}

        states_to_save['y_pred_data'] = []

        for i_batch, (y_pred_data, x_data) in enumerate(zip(y_pred_data_ls, x_data_ls)):
            y_pred_data = y_pred_data.detach().cpu().numpy()
            states_to_save['y_pred_data'].append(y_pred_data)

            for key in keys_to_save:
                value = x_data[key]
                x_data_val_ = (
                    value.detach().cpu().numpy()
                    if torch.is_tensor(value)
                    else np.asarray(value)
                )
                assert len(y_pred_data) == len(x_data_val_)
                states_to_save[key].append(x_data_val_)

        for key in states_to_save:
            states_to_save[key] = np.concatenate(states_to_save[key], axis=0)

        # clean up the cfg and remove any path related fields
        cfg_ = copy.deepcopy(self.cfg.yml_dict)

        def _remove_path_fields(cfg):
            for k in list(cfg.keys()):
                if 'path' in k or 'dir' in k:
                    cfg.pop(k)
                elif isinstance(cfg[k], dict):
                    _remove_path_fields(cfg[k])
                # Nur Strings sind Pfade: os.path.isfile(2) wuerde sonst den
                # Dateideskriptor 2 (stderr, im Cluster-Log eine Datei) pruefen
                # und den Konfigwert ``agents: 2`` still aus den Metadaten loeschen.
                elif isinstance(cfg[k], str) and (
                    os.path.isdir(cfg[k]) or os.path.isfile(cfg[k])
                ):
                    cfg.pop(k)

        _remove_path_fields(cfg_)

        num_datapoints = len(states_to_save['y_pred_data'])
        meta_data = {
            'cfg': cfg_,
            'size': num_datapoints,
            'schema_version': 2 if 'scene_id' in keys_to_save else 1,
            'scene_key': 'scene_id' if 'scene_id' in keys_to_save else None,
            'padded_agents': 'context_mask' in keys_to_save,
            'past_traj_min': cache_config_value(
                self.cfg, 'past_traj_min'
            ),
            'past_traj_max': cache_config_value(
                self.cfg, 'past_traj_max'
            ),
            'fut_traj_min': cache_config_value(
                self.cfg, 'fut_traj_min'
            ),
            'fut_traj_max': cache_config_value(
                self.cfg, 'fut_traj_max'
            ),
            'past_frames': cache_config_value(self.cfg, 'past_frames'),
            'future_frames': cache_config_value(
                self.cfg, 'future_frames'
            ),
            'target_dt': cache_config_value(
                self.cfg, 'target_dt', self.cfg.get('dt', None)
            ),
        }

        states_to_save['meta_data'] = meta_data
        
        # save_path = os.path.join(self.cfg.sample_dir, f'{file_name}.npz')
        # np.savez_compressed(save_path, **states_to_save)

        save_path = os.path.join(self.cfg.sample_dir, f'{file_name}.pkl')
        self.logger.info("Saving the IMLE samples to {}".format(save_path))
        pickle.dump(states_to_save, open(save_path, 'wb'))


    def eval_dataloader(self, testing_mode=False, training_err_check=False):
        """
        General API to evaluate the dataloader/dataset
        """
        ### turn on the eval mode
        self.imle_model.eval()   
        self.ema.ema_model.eval()
        self.logger.info('Record the statistics of samples from the denoising model')

        if testing_mode:
            self.logger.info('Start recording test set ADE/FDE...')
            status = 'test'
            dl = self.test_loader
        elif training_err_check:
            self.logger.info('Start recording training set ADE/FDE...')
            status = 'train'
            dl = self.train_loader
        else:
            self.logger.info('Start recording validation set ADE/FDE...')
            status = 'val'
            dl = self.val_loader
      
        ### setup the performance dict
        horizon_frames = evaluation_horizon_frames(self.cfg.future_frames)
        horizon_count = len(horizon_frames)
        performance = {
            key: [0] * horizon_count
            for key in (
                'FDE_min', 'ADE_min', 'FDE_avg', 'ADE_avg',
                'A_var', 'F_var', 'MASD',
            )
        }
        performance_joint = {
            key: [0] * horizon_count
            for key in ('JFDE_min', 'JADE_min', 'JFDE_avg', 'JADE_avg')
        }
        diagnostic_sums = {
            'strict_agent_count': 0,
            'direction_count': 0,
            'direction_error_deg_sum': 0.0,
            'speed_error_mps_sum': 0.0,
            'predicted_speed_mps_sum': 0.0,
            'true_speed_mps_sum': 0.0,
            'acceleration_error_mps2_sum': 0.0,
            'predicted_new_collision_pairs': 0,
            'true_new_collision_pairs': 0,
            'collision_scene_count': 0,
        }
        selected_mode_histogram = None
        performance_observed = {
            'ADE_min_observed_censored': [0] * horizon_count,
            'FDE_min_observed_censored': [0] * horizon_count,
            'ADE_avg_observed_censored': [0] * horizon_count,
            'FDE_avg_observed_censored': [0] * horizon_count,
            'JADE_min_observed_censored': [0] * horizon_count,
            'JFDE_min_observed_censored': [0] * horizon_count,
            'JADE_avg_observed_censored': [0] * horizon_count,
            'JFDE_avg_observed_censored': [0] * horizon_count,
        }
        num_observed_prediction_slots_by_horizon = [0] * horizon_count
        num_observed_prediction_scenes_by_horizon = [0] * horizon_count
        num_trajs = 0
        num_scenes = 0
        num_target_scenes = 0
        num_context_slots = 0
        num_prediction_slots = 0
        num_prediction_scenes = 0
        num_context_only_slots = 0
        num_partial_context_slots = 0
        num_partial_future_prediction_slots = 0
        num_unobserved_future_prediction_slots = 0
        seen_scene_ids = set()
        fut_traj_gt = None
        frame_dt = self.cfg.get('target_dt', self.cfg.get('dt', 0.4))
        ### record running time (CUDA events only when CUDA exists; CPU/MPS use wall clock)
        use_cuda_timer = torch.cuda.is_available()
        if use_cuda_timer:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            start_time = perf_counter()
        for i_batch, data in enumerate(dl):
            data = move_batch_to_device(data, self.device)
            target_reference = data['fut_traj_original_scale']
            context_mask, target_mask = resolve_agent_masks(data, target_reference)
            prediction_mask = resolve_prediction_mask(
                data,
                target_reference,
                context_mask=context_mask,
                target_mask=target_mask,
            )
            future_valid_mask = resolve_future_valid_mask(
                data,
                target_reference,
                prediction_mask,
                target_mask,
            )
            scene_ids = resolve_scene_ids(data, target_reference.shape[0])
            update_seen_scene_ids(scene_ids, seen_scene_ids)

            pred_traj = self.sample_from_imle(data)

            fut_traj = target_reference  # [B,A,T,D]
            if tuple(pred_traj.shape[i] for i in (0, 2, 3)) != (
                fut_traj.shape[0],
                fut_traj.shape[1],
                fut_traj.shape[2],
            ):
                raise ValueError(
                    "prediction/target shape mismatch: "
                    f"pred={tuple(pred_traj.shape)}, target={tuple(fut_traj.shape)}"
                )
            fut_traj_gt = fut_traj[:, None].expand(
                -1, pred_traj.shape[1], -1, -1, -1
            )
            distances = (fut_traj_gt - pred_traj).norm(p=2, dim=-1)
            past_metric = data.get('past_traj_original_scale')
            anchor_abs = (
                past_metric[:, :, -1, :2]
                if past_metric is not None
                else pred_traj.new_zeros(
                    (pred_traj.shape[0], pred_traj.shape[2], 2)
                )
            )
            batch_diagnostics = compute_joint_scene_diagnostics(
                pred_traj,
                fut_traj,
                target_mask,
                anchor_abs,
                dt_seconds=frame_dt,
                collision_radius_m=float(
                    self.cfg.get('collision_radius_m', 0.4)
                ),
            )
            selected_modes = batch_diagnostics.pop('best_mode')
            if selected_mode_histogram is None:
                selected_mode_histogram = np.zeros(
                    pred_traj.shape[1], dtype=np.int64
                )
            selected_mode_histogram += np.bincount(
                selected_modes.detach().cpu().numpy(),
                minlength=len(selected_mode_histogram),
            )[:len(selected_mode_histogram)]
            for key in diagnostic_sums:
                diagnostic_sums[key] += batch_diagnostics[key]
                
            for horizon_index, end_frame in enumerate(horizon_frames):
                ade, fde, ade_avg, fde_avg = self.compute_ADE_FDE(
                    distances, end_frame, target_mask
                )
                jade, jfde, jade_avg, jfde_avg = self.compute_JADE_JFDE(
                    distances, end_frame, target_mask
                )
                a_var, f_var = self.compute_avar_fvar(
                    pred_traj, end_frame, target_mask
                )
                masd = self.compute_MASD(pred_traj, end_frame, target_mask)
                performance_joint['JADE_min'][horizon_index] += jade.item()
                performance_joint['JFDE_min'][horizon_index] += jfde.item()
                performance_joint['JADE_avg'][horizon_index] += jade_avg.item()
                performance_joint['JFDE_avg'][horizon_index] += jfde_avg.item()
                performance['ADE_min'][horizon_index] += ade.item()
                performance['FDE_min'][horizon_index] += fde.item()
                performance['ADE_avg'][horizon_index] += ade_avg.item()
                performance['FDE_avg'][horizon_index] += fde_avg.item()
                performance['A_var'][horizon_index] += a_var.item()
                performance['F_var'][horizon_index] += f_var.item()
                performance['MASD'][horizon_index] += masd.item()

                observed_mask = prediction_mask & future_valid_mask[
                    ..., :end_frame
                ].all(dim=-1)
                (
                    observed_ade,
                    observed_fde,
                    observed_ade_avg,
                    observed_fde_avg,
                ) = self.compute_ADE_FDE(
                    distances, end_frame, observed_mask
                )
                (
                    observed_jade,
                    observed_jfde,
                    observed_jade_avg,
                    observed_jfde_avg,
                ) = self.compute_JADE_JFDE(
                    distances, end_frame, observed_mask
                )
                observed_index = horizon_index
                performance_observed[
                    'ADE_min_observed_censored'
                ][observed_index] += observed_ade.item()
                performance_observed[
                    'FDE_min_observed_censored'
                ][observed_index] += observed_fde.item()
                performance_observed[
                    'ADE_avg_observed_censored'
                ][observed_index] += observed_ade_avg.item()
                performance_observed[
                    'FDE_avg_observed_censored'
                ][observed_index] += observed_fde_avg.item()
                performance_observed[
                    'JADE_min_observed_censored'
                ][observed_index] += observed_jade.item()
                performance_observed[
                    'JFDE_min_observed_censored'
                ][observed_index] += observed_jfde.item()
                performance_observed[
                    'JADE_avg_observed_censored'
                ][observed_index] += observed_jade_avg.item()
                performance_observed[
                    'JFDE_avg_observed_censored'
                ][observed_index] += observed_jfde_avg.item()
                num_observed_prediction_slots_by_horizon[
                    observed_index
                ] += int(observed_mask.sum().item())
                num_observed_prediction_scenes_by_horizon[
                    observed_index
                ] += int(observed_mask.any(dim=-1).sum().item())
             
            num_trajs += int(target_mask.sum().item())
            num_scenes += int(target_mask.shape[0])
            num_target_scenes += int(target_mask.any(dim=-1).sum().item())
            num_context_slots += int(context_mask.sum().item())
            num_prediction_slots += int(prediction_mask.sum().item())
            num_prediction_scenes += int(
                prediction_mask.any(dim=-1).sum().item()
            )
            num_context_only_slots += int((context_mask & ~target_mask).sum().item())
            has_any_future = future_valid_mask.any(dim=-1)
            has_full_future = future_valid_mask.all(dim=-1)
            num_partial_future_prediction_slots += int(
                (
                    prediction_mask
                    & has_any_future
                    & ~has_full_future
                ).sum().item()
            )
            num_unobserved_future_prediction_slots += int(
                (prediction_mask & ~has_any_future).sum().item()
            )
            past_valid_mask = data.get('past_valid_mask')
            if past_valid_mask is not None:
                if tuple(past_valid_mask.shape[:2]) != tuple(context_mask.shape):
                    raise ValueError(
                        "past_valid_mask must start with [B,A], got "
                        f"{tuple(past_valid_mask.shape)}"
                    )
                partial_context = context_mask & ~past_valid_mask.bool().all(dim=-1)
                num_partial_context_slots += int(partial_context.sum().item())

            # save the imle samples
            max_saved_sample_batches = getattr(
                self, "max_saved_sample_batches", None
            )
            if self.save_samples and (
                max_saved_sample_batches in (None, 0)
                or i_batch < max_saved_sample_batches
            ):
                num_datapoints = len(pred_traj)

                y_pred_data_ls = [pred_traj]
                x_data_ls = [data]

                solver_tag = self.cfg.get('solver_tag', '')
                save_name = f'imle_samples_{status}_batch_{i_batch}_{num_datapoints}_{solver_tag}'
                self.save_latent_states(y_pred_data_ls, x_data_ls, save_name)
                
                y_pred_data_ls, x_data_ls = [], []

        if num_trajs == 0:
            raise RuntimeError(f"{status} evaluation contains no target agents")
        if num_target_scenes == 0:
            raise RuntimeError(f"{status} evaluation contains no scenes with targets")
        if use_cuda_timer:
            end.record()
            torch.cuda.synchronize()
            elapsed_ms = start.elapsed_time(end)
        else:
            elapsed_ms = (perf_counter() - start_time) * 1000.0
        self.logger.info(f'Time elapsed: {elapsed_ms:.5f} ms')
        self.logger.info(f'Time elapsed per scene: {elapsed_ms/len(dl.dataset):.5f} ms')
        self.logger.info(f'Number of scenes: {len(dl.dataset)}')
        cur_epoch = self.step // (self.train_num_steps // self.cfg.OPTIMIZATION.NUM_EPOCHS)
        if not testing_mode: 
            self.logger.info(
                f'{self.step}/{self.train_num_steps}, running inference on '
                f'{num_trajs} strict target slots and '
                f'{num_prediction_slots} prediction slots in '
                f'{num_target_scenes}/{num_scenes} strict-target scenes'
            )
            for time, end_frame in enumerate(horizon_frames):
                if self.tb_log:
                    horizon = end_frame * frame_dt
                    self.tb_log.add_scalar(f'eval_{status}/ADE_min_{horizon:.1f}s', performance['ADE_min'][time]/num_trajs, cur_epoch)
                    self.tb_log.add_scalar(f'eval_{status}/FDE_min_{horizon:.1f}s', performance['FDE_min'][time]/num_trajs, cur_epoch)
                    self.tb_log.add_scalar(f'eval_{status}/ADE_avg_{horizon:.1f}s', performance['ADE_avg'][time]/num_trajs, cur_epoch)
                    self.tb_log.add_scalar(f'eval_{status}/FDE_avg_{horizon:.1f}s', performance['FDE_avg'][time]/num_trajs, cur_epoch)
                    self.tb_log.add_scalar(f'eval_{status}/JADE_min_{horizon:.1f}s', performance_joint['JADE_min'][time]/num_target_scenes, cur_epoch)
                    self.tb_log.add_scalar(f'eval_{status}/JFDE_min_{horizon:.1f}s', performance_joint['JFDE_min'][time]/num_target_scenes, cur_epoch)
                    self.tb_log.add_scalar(f'eval_{status}/JADE_avg_{horizon:.1f}s', performance_joint['JADE_avg'][time]/num_target_scenes, cur_epoch)
                    self.tb_log.add_scalar(f'eval_{status}/JFDE_avg_{horizon:.1f}s', performance_joint['JFDE_avg'][time]/num_target_scenes, cur_epoch)
                    observed_slots = (
                        num_observed_prediction_slots_by_horizon[time]
                    )
                    observed_scenes = (
                        num_observed_prediction_scenes_by_horizon[time]
                    )
                    if observed_slots:
                        for key in (
                            'ADE_min_observed_censored',
                            'FDE_min_observed_censored',
                            'ADE_avg_observed_censored',
                            'FDE_avg_observed_censored',
                        ):
                            self.tb_log.add_scalar(
                                f'eval_{status}/{key}_{horizon:.1f}s',
                                performance_observed[key][time]
                                / observed_slots,
                                cur_epoch,
                            )
                    if observed_scenes:
                        for key in (
                            'JADE_min_observed_censored',
                            'JFDE_min_observed_censored',
                            'JADE_avg_observed_censored',
                            'JFDE_avg_observed_censored',
                        ):
                            self.tb_log.add_scalar(
                                f'eval_{status}/{key}_{horizon:.1f}s',
                                performance_observed[key][time]
                                / observed_scenes,
                                cur_epoch,
                            )

        # print out the performance
        for time, end_frame in enumerate(horizon_frames):
            horizon = end_frame * frame_dt
            self.logger.info('--ADE_min({:.1f}s): {:.7f}\t--FDE_min({:.1f}s): {:.7f}'.format(
                horizon, performance['ADE_min'][time]/num_trajs, horizon, performance['FDE_min'][time]/num_trajs))

      
        for time, end_frame in enumerate(horizon_frames):
            horizon = end_frame * frame_dt
            self.logger.info('--ADE_avg({:.1f}s): {:.7f}\t--FDE_avg({:.1f}s): {:.7f}'.format(
                horizon, performance['ADE_avg'][time]/num_trajs, horizon, performance['FDE_avg'][time]/num_trajs))
        
        for time, end_frame in enumerate(horizon_frames):
            horizon = end_frame * frame_dt
            self.logger.info('--AVar({:.1f}s): {:.7f}\t--FVar({:.1f}s): {:.7f}'.format(
                horizon, performance['A_var'][time]/num_trajs, horizon, performance['F_var'][time]/num_trajs))

        for time, end_frame in enumerate(horizon_frames):
            horizon = end_frame * frame_dt
            self.logger.info('--MASD({:.1f}s): {:.7f}'.format(
                horizon, performance['MASD'][time]/num_trajs))

        # print out the joint performance
        for time, end_frame in enumerate(horizon_frames):
            horizon = end_frame * frame_dt
            self.logger.info('--JADE_min({:.1f}s): {:.7f}\t--JFDE_min({:.1f}s): {:.7f}'.format(
                horizon, performance_joint['JADE_min'][time]/num_target_scenes, horizon, performance_joint['JFDE_min'][time]/num_target_scenes))
            
        for time, end_frame in enumerate(horizon_frames):
            horizon = end_frame * frame_dt
            self.logger.info('--JADE_avg({:.1f}s): {:.7f}\t--JFDE_avg({:.1f}s): {:.7f}'.format(
                horizon, performance_joint['JADE_avg'][time]/num_target_scenes, horizon, performance_joint['JFDE_avg'][time]/num_target_scenes))

        for time, end_frame in enumerate(horizon_frames):
            horizon = end_frame * frame_dt
            observed_slots = num_observed_prediction_slots_by_horizon[time]
            observed_scenes = num_observed_prediction_scenes_by_horizon[time]
            if observed_slots and observed_scenes:
                self.logger.info(
                    '--ADE_min_observed_censored({:.1f}s): {:.7f}\t'
                    '--JADE_min_observed_censored({:.1f}s): {:.7f}\t'
                    '[{} slots / {} scenes]'.format(
                        horizon,
                        performance_observed[
                            'ADE_min_observed_censored'
                        ][time] / observed_slots,
                        horizon,
                        performance_observed[
                            'JADE_min_observed_censored'
                        ][time] / observed_scenes,
                        observed_slots,
                        observed_scenes,
                    )
                )

        # Metriken zusaetzlich maschinenlesbar ablegen (liest src/run_experiment.py)
        metrics = {k: [v / num_trajs for v in vals]
                   for k, vals in performance.items()}
        metrics.update({
            k: [v / num_target_scenes for v in vals]
            for k, vals in performance_joint.items()
        })
        for key, values in performance_observed.items():
            denominators = (
                num_observed_prediction_scenes_by_horizon
                if key.startswith(('JADE', 'JFDE'))
                else num_observed_prediction_slots_by_horizon
            )
            metrics[key] = [
                value / denominator if denominator else None
                for value, denominator in zip(values, denominators)
            ]
        metrics['horizons_s'] = [
            round(end_frame * frame_dt, 3)
            for end_frame in horizon_frames
        ]
        metrics['num_trajs'] = num_trajs
        metrics['num_scenes'] = num_scenes
        metrics['num_context_scenes'] = num_scenes
        metrics['num_target_scenes'] = num_target_scenes
        metrics['num_strict_target_scenes'] = num_target_scenes
        metrics['num_prediction_scenes'] = num_prediction_scenes
        metrics['num_context_slots'] = num_context_slots
        metrics['num_prediction_slots'] = num_prediction_slots
        metrics['num_target_slots'] = num_trajs
        metrics['num_strict_target_slots'] = num_trajs
        metrics['num_partial_prediction_slots'] = (
            num_prediction_slots - num_trajs
        )
        metrics['num_context_only_slots'] = num_context_only_slots
        metrics['num_partial_context_slots'] = num_partial_context_slots
        metrics['num_partial_future_prediction_slots'] = (
            num_partial_future_prediction_slots
        )
        metrics['num_unobserved_future_prediction_slots'] = (
            num_unobserved_future_prediction_slots
        )
        metrics['num_observed_prediction_slots_by_horizon'] = (
            num_observed_prediction_slots_by_horizon
        )
        metrics['num_observed_prediction_scenes_by_horizon'] = (
            num_observed_prediction_scenes_by_horizon
        )
        if selected_mode_histogram is None:
            selected_mode_histogram = np.zeros(0, dtype=np.int64)
        diagnostic_agents = max(
            int(diagnostic_sums['strict_agent_count']), 1
        )
        direction_count = max(int(diagnostic_sums['direction_count']), 1)
        diagnostic_scenes = max(
            int(diagnostic_sums['collision_scene_count']), 1
        )
        metrics['joint_mode_diagnostics'] = {
            'direction_error_deg_mean': (
                diagnostic_sums['direction_error_deg_sum'] / direction_count
            ),
            'speed_error_mps_mean': (
                diagnostic_sums['speed_error_mps_sum'] / diagnostic_agents
            ),
            'predicted_speed_mps_mean': (
                diagnostic_sums['predicted_speed_mps_sum'] / diagnostic_agents
            ),
            'true_speed_mps_mean': (
                diagnostic_sums['true_speed_mps_sum'] / diagnostic_agents
            ),
            'acceleration_error_mps2_mean': (
                diagnostic_sums['acceleration_error_mps2_sum']
                / diagnostic_agents
            ),
            'predicted_new_collision_pairs': int(
                diagnostic_sums['predicted_new_collision_pairs']
            ),
            'true_new_collision_pairs': int(
                diagnostic_sums['true_new_collision_pairs']
            ),
            'new_collision_pair_excess': int(
                diagnostic_sums['predicted_new_collision_pairs']
                - diagnostic_sums['true_new_collision_pairs']
            ),
            'predicted_new_collision_pairs_per_scene': (
                diagnostic_sums['predicted_new_collision_pairs']
                / diagnostic_scenes
            ),
            'selected_joint_mode_histogram': (
                selected_mode_histogram.tolist()
            ),
            'selected_joint_mode_unique': int(
                np.count_nonzero(selected_mode_histogram)
            ),
            'selected_joint_mode_entropy_normalized': float(
                -np.sum(
                    np.where(
                        selected_mode_histogram > 0,
                        (selected_mode_histogram / max(
                            selected_mode_histogram.sum(), 1
                        ))
                        * np.log(
                            np.maximum(
                                selected_mode_histogram / max(
                                    selected_mode_histogram.sum(), 1
                                ),
                                np.finfo(np.float64).tiny,
                            )
                        ),
                        0.0,
                    )
                ) / max(np.log(max(len(selected_mode_histogram), 1)), 1.0)
            ),
        }
        with open(os.path.join(self.cfg.cfg_dir, f'metrics_{status}.json'), 'w') as f:
            json.dump(metrics, f, indent=2)

        performance.update(performance_joint)
        performance['num_target_scenes'] = num_target_scenes
        return fut_traj_gt, performance, num_trajs
