# Git hooks (for the author of the pack)

Users of the nodes do not need this. Git does not take hooks from a repository by itself: run this once in every new
clone, in the pack folder (Git Bash or PowerShell):

    git config core.hooksPath "$(git rev-parse --show-toplevel)/tools/hooks"

- `pre-commit`: what the commit contains goes through `tests/check_private.py` (paths, names and words that belong to
  one machine or person).
- `pre-push`: every commit that would be sent goes through the same check, the version must have its README and
  changelog entry (`tests/check_release.py`), and local backup branches are refused.

The words that are private to you are in `private/privacy_terms.txt` (git-ignored, one per line): copy that file to a
new clone too, else only the general rules are checked.

GitHub runs the same two checks and a few light tests before it publishes to the Comfy Registry
(`.github/workflows/publish_action.yml`).
