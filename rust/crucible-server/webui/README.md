# The llama.cpp Web UI build

`make webui` (tools/build_webui.sh) builds llama-chat, the Web UI of llama.cpp, from its pinned source into `dist/`
here. The next `make crucible` embeds those files in the binary, and `crucible serve --llama-ui on` serves them. The
build is not kept in git: only this file is, so that the Cargo build script always has a directory to watch.

`CRUCIBLE_WEBUI_DIR=<dir>` at build time embeds another build instead; `--llama-ui-static <dir>` at run time serves one
from disk without a rebuild. llama.cpp, and so the built UI, is under the MIT license.
