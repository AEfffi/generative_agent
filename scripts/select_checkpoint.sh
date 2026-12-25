# Reproduzierbare Checkpoint-Auswahl fuer Auswertungsjobs.
#
# Zum Einbinden gedacht: `source scripts/select_checkpoint.sh`.
#
# `find ... -print -quit` nimmt den ersten Treffer der Dateisystemreihenfolge.
# Liegen mehrere Laeufe nebeneinander, waehlt das faktisch zufaellig aus und
# die Auswertung ist nicht reproduzierbar. Deshalb gilt hier:
#   * ein explizit gesetzter Pfad hat Vorrang und muss existieren,
#   * sonst muss die Suche genau einen Treffer liefern,
#   * bei null oder mehreren Treffern bricht der Aufruf mit einer Liste der
#     Kandidaten ab, statt still einen davon zu nehmen.

select_checkpoint() {
  local label="$1"
  local search_dir="$2"
  local relative_pattern="$3"
  local override="${4:-}"

  if [ -n "${override}" ]; then
    if [ ! -f "${override}" ]; then
      echo "Fehler: ${label}: explizit gesetzter Checkpoint fehlt: ${override}" >&2
      return 1
    fi
    printf '%s\n' "${override}"
    return 0
  fi

  if [ ! -d "${search_dir}" ]; then
    echo "Fehler: ${label}: Suchverzeichnis fehlt: ${search_dir}" >&2
    return 1
  fi

  local matches
  matches="$(find "${search_dir}" -path "*/${relative_pattern}" -type f 2>/dev/null | LC_ALL=C sort)"
  local count=0
  if [ -n "${matches}" ]; then
    count="$(printf '%s\n' "${matches}" | wc -l | tr -d '[:space:]')"
  fi

  if [ "${count}" -eq 0 ]; then
    echo "Fehler: ${label}: kein Checkpoint '${relative_pattern}' unter ${search_dir}." >&2
    return 1
  fi
  if [ "${count}" -gt 1 ]; then
    echo "Fehler: ${label}: ${count} passende Checkpoints unter ${search_dir}:" >&2
    printf '%s\n' "${matches}" | sed 's/^/  /' >&2
    echo "  Genau einen davon explizit setzen, statt zufaellig zu waehlen." >&2
    return 1
  fi

  printf '%s\n' "${matches}"
}
