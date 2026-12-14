# Source after activating the root .venv; no SDK environment is injected.
FLASH_ALOHA_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$FLASH_ALOHA_ROOT/src:$FLASH_ALOHA_ROOT/src/kdl_parser/kdl_parser_py:$FLASH_ALOHA_ROOT${PYTHONPATH:+:$PYTHONPATH}"
