parse_infer_options() {
  local gpu_variable="$1"
  local variable
  shift

  while (( $# > 0 )); do
    case "$1" in
      --gpu) variable="$gpu_variable" ;;
      --prompt) variable=PROMPT ;;
      --prompt-index) variable=PROMPT_INDEX ;;
      --seed) variable=SEED ;;
      --output) variable=OUTPUT ;;
      *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; return 2 ;;
    esac
    if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
      printf 'Expected a value for %s\n' "$1" >&2
      return 2
    fi
    if [[ ( "$1" == --gpu || "$1" == --prompt-index ) && ! "$2" =~ ^[0-9]+$ ]]; then
      printf '%s expects a non-negative index\n' "$1" >&2
      return 2
    fi
    [[ "$1" != --prompt-index ]] || export PROMPT=
    export "$variable=$2"
    shift 2
  done
}
