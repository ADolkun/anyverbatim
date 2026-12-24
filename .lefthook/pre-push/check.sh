#!/bin/sh
# A script and not `run:`: lefthook skips a pre-push command when HEAD matches its upstream, so a push of another
# branch or a tag would go unchecked. A linked worktree's hooks export GIT_*, and a job that runs git in another
# directory must not inherit them.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
exec uv run --locked lefthook run check
