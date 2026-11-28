#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

HF_OUT_DIR="${HF_OUT_DIR:-$REPO_ROOT/hf_space_dist}"
HF_SPACE_URL="${HF_SPACE_URL:-https://huggingface.co/spaces/vjevktvss/traversal-ai}"
HF_USERNAME="${HF_USERNAME:-vjevktvss}"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-${HF_HOME:-$HOME/.cache/huggingface}/token}"
MAX_GITHUB_FILE_MB="${MAX_GITHUB_FILE_MB:-50}"

COMMIT_MSG=""
GITHUB_ONLY=false
HF_ONLY=false
NO_COMMIT=false
SKIP_BUNDLE=false
EXPORT_MODELS=false
FORCE_HF=false
ALLOW_LARGE_FILES=false
DRY_RUN=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Bundle, commit, and push Traversal updates to GitHub and Hugging Face Spaces.

Options:
  -m, --message <msg>    Commit message for both repositories
                         (default: "Update Traversal (YYYY-MM-DD HH:MM)")
  --github-only          Only commit and push to GitHub (origin)
  --hf-only              Only bundle, commit, and push to Hugging Face Space
  --no-commit            Skip staging/committing; only push existing commits
  --skip-bundle          Skip running prepare_hf_space.py before pushing to HF
  --export-models        Run prepare_online_bots.py --export --threads 2 first
  --force-hf             Pass --force-with-lease when pushing to Hugging Face
  --allow-large-files    Bypass the ${MAX_GITHUB_FILE_MB} MB GitHub file-size guard
  --dry-run              Preview checks and planned commands without modifying anything
  -h, --help             Show this help message and exit

Environment variables:
  HF_TOKEN               Optional Hugging Face Write token (auto-reads $HF_TOKEN_FILE if unset)
  HF_TOKEN_FILE          Path to cached HF token file (default: $HF_TOKEN_FILE)
  HF_USERNAME            Hugging Face username for git HTTPS auth (default: $HF_USERNAME)
  HF_SPACE_URL           Override HF Space URL (default: $HF_SPACE_URL)
  HF_OUT_DIR             Override HF staging dir (default: $HF_OUT_DIR)
  MAX_GITHUB_FILE_MB     Max file size guard for GitHub in MB (default: $MAX_GITHUB_FILE_MB)

Examples:
  ./push_all.sh --dry-run
  ./push_all.sh -m "Update UI and AI weights"
  ./push_all.sh --hf-only -m "Deploy updated Space"
  HF_TOKEN=hf_xxx ./push_all.sh --hf-only
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -m|--message)
            if [[ $# -lt 2 ]]; then
                echo "Error: $1 requires a commit message argument." >&2
                exit 1
            fi
            COMMIT_MSG="$2"
            shift 2
            ;;
        --github-only)
            GITHUB_ONLY=true
            shift
            ;;
        --hf-only)
            HF_ONLY=true
            shift
            ;;
        --no-commit)
            NO_COMMIT=true
            shift
            ;;
        --skip-bundle)
            SKIP_BUNDLE=true
            shift
            ;;
        --export-models)
            EXPORT_MODELS=true
            shift
            ;;
        --force-hf)
            FORCE_HF=true
            shift
            ;;
        --allow-large-files)
            ALLOW_LARGE_FILES=true
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$1'. Use --help for usage." >&2
            exit 1
            ;;
    esac
done

if $GITHUB_ONLY && $HF_ONLY; then
    echo "Error: --github-only and --hf-only cannot be used together." >&2
    exit 1
fi

if [[ -z "$COMMIT_MSG" ]]; then
    COMMIT_MSG="Update Traversal ($(date '+%Y-%m-%d %H:%M'))"
fi

check_github_large_files() {
    local max_bytes=$((MAX_GITHUB_FILE_MB * 1024 * 1024))
    local -a oversized=()
    local file size size_mb

    while IFS= read -r -d '' file; do
        if [[ -f "$REPO_ROOT/$file" ]]; then
            size="$(stat -c %s "$REPO_ROOT/$file")"
            if (( size > max_bytes )); then
                size_mb="$(awk -v s="$size" 'BEGIN { printf "%.1f", s / 1048576 }')"
                oversized+=("  - $file (${size_mb} MB)")
            fi
        fi
    done < <(git -C "$REPO_ROOT" ls-files --others --modified --exclude-standard -z)

    if (( ${#oversized[@]} > 0 )); then
        echo "[GitHub] ERROR: Found untracked/modified file(s) larger than ${MAX_GITHUB_FILE_MB} MB:" >&2
        printf '%s\n' "${oversized[@]}" >&2
        echo "" >&2
        echo "Adding large folders (such as Demo/) to .gitignore is recommended before pushing to GitHub." >&2
        echo "If you genuinely want to commit and push them, re-run with --allow-large-files." >&2
        return 1
    fi
}

push_github() {
    echo "=== [GitHub] Repository: $REPO_ROOT ==="
    local branch
    branch="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD)"
    if [[ "$branch" == "HEAD" ]]; then
        echo "[GitHub] ERROR: Detached HEAD state. Checkout a branch before pushing." >&2
        return 1
    fi

    if ! $NO_COMMIT; then
        if ! $ALLOW_LARGE_FILES; then
            check_github_large_files
        fi

        if $DRY_RUN; then
            echo "[GitHub] [dry-run] Working tree status:"
            git -C "$REPO_ROOT" status -s || true
            echo "[GitHub] [dry-run] Would run: git -C \"$REPO_ROOT\" add -A"
            echo "[GitHub] [dry-run] Would run: git -C \"$REPO_ROOT\" commit -m \"$COMMIT_MSG\" (if changes staged)"
        else
            git -C "$REPO_ROOT" add -A
            if ! git -C "$REPO_ROOT" diff --cached --quiet; then
                git -C "$REPO_ROOT" commit -m "$COMMIT_MSG"
            else
                echo "[GitHub] No staged changes to commit."
            fi
        fi
    fi

    if $DRY_RUN; then
        echo "[GitHub] [dry-run] Would run: git -C \"$REPO_ROOT\" push origin \"$branch\""
        return 0
    fi

    echo "[GitHub] Pushing branch '$branch' to origin..."
    git -C "$REPO_ROOT" push origin "$branch"
    echo "[GitHub] Push complete."
}

push_hf() {
    echo "=== [Hugging Face Space] $HF_SPACE_URL ==="

    if ! command -v git-lfs >/dev/null 2>&1; then
        echo "[HF] ERROR: git-lfs is not installed. Install it first (e.g. sudo apt install git-lfs)." >&2
        return 1
    fi

    if $EXPORT_MODELS || [[ ! -f "$REPO_ROOT/deploy_models/train_v8/best.pt" ]]; then
        if $DRY_RUN; then
            echo "[HF] [dry-run] Would run: (cd \"$REPO_ROOT\" && \"$PYTHON_BIN\" prepare_online_bots.py --export --threads 2)"
        else
            echo "[HF] Exporting compact deployment models..."
            (cd "$REPO_ROOT" && "$PYTHON_BIN" prepare_online_bots.py --export --threads 2)
        fi
    fi

    if ! $SKIP_BUNDLE; then
        if $DRY_RUN; then
            echo "[HF] [dry-run] Would run: (cd \"$REPO_ROOT\" && \"$PYTHON_BIN\" prepare_hf_space.py --out-dir \"$HF_OUT_DIR\")"
        else
            echo "[HF] Packaging Space bundle into $HF_OUT_DIR..."
            (cd "$REPO_ROOT" && "$PYTHON_BIN" prepare_hf_space.py --out-dir "$HF_OUT_DIR")
        fi
    fi

    if $DRY_RUN; then
        if [[ ! -d "$HF_OUT_DIR/.git" ]]; then
            echo "[HF] [dry-run] Would initialize git + git-lfs repo at \"$HF_OUT_DIR\" with origin \"$HF_SPACE_URL\" (branch main)."
        else
            local current_url=""
            current_url="$(git -C "$HF_OUT_DIR" remote get-url origin 2>/dev/null || true)"
            if [[ "$current_url" != "$HF_SPACE_URL" ]]; then
                echo "[HF] [dry-run] Would set remote origin to \"$HF_SPACE_URL\" (currently: \"${current_url:-none}\")."
            fi
        fi
    else
        mkdir -p "$HF_OUT_DIR"
        if [[ ! -d "$HF_OUT_DIR/.git" ]]; then
            git -C "$HF_OUT_DIR" init
        fi
        git -C "$HF_OUT_DIR" lfs install --local >/dev/null
        git -C "$HF_OUT_DIR" branch -M main

        local current_url=""
        current_url="$(git -C "$HF_OUT_DIR" remote get-url origin 2>/dev/null || true)"
        if [[ -z "$current_url" ]]; then
            git -C "$HF_OUT_DIR" remote add origin "$HF_SPACE_URL"
        elif [[ "$current_url" != "$HF_SPACE_URL" ]]; then
            git -C "$HF_OUT_DIR" remote set-url origin "$HF_SPACE_URL"
        fi
    fi

    if ! $NO_COMMIT; then
        if $DRY_RUN; then
            if [[ -d "$HF_OUT_DIR/.git" ]]; then
                echo "[HF] [dry-run] Staging repo status:"
                git -C "$HF_OUT_DIR" status -s || true
            fi
            echo "[HF] [dry-run] Would run: git -C \"$HF_OUT_DIR\" add -A"
            echo "[HF] [dry-run] Would run: git -C \"$HF_OUT_DIR\" commit -m \"$COMMIT_MSG\" (if changes staged)"
        else
            git -C "$HF_OUT_DIR" add -A
            if ! git -C "$HF_OUT_DIR" diff --cached --quiet; then
                git -C "$HF_OUT_DIR" commit -m "$COMMIT_MSG"
            else
                echo "[HF] No staged changes to commit."
            fi
        fi
    fi

    local resolved_token=""
    local token_source=""
    if [[ -n "${HF_TOKEN:-}" ]]; then
        resolved_token="$HF_TOKEN"
        token_source="HF_TOKEN env var"
    elif [[ -r "$HF_TOKEN_FILE" ]]; then
        resolved_token="$(tr -d '\r\n' < "$HF_TOKEN_FILE" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
        if [[ -n "$resolved_token" ]]; then
            token_source="$HF_TOKEN_FILE"
        fi
    fi

    local -a push_args=(-u origin main)
    if $FORCE_HF; then
        push_args+=(--force-with-lease)
    fi

    if $DRY_RUN; then
        if [[ -n "$resolved_token" ]]; then
            echo "[HF] [dry-run] Auth: token from $token_source (username: $HF_USERNAME)"
        else
            echo "[HF] [dry-run] Auth: default git credentials (no token found at $HF_TOKEN_FILE)"
        fi
        echo "[HF] [dry-run] Would run: git -C \"$HF_OUT_DIR\" push ${push_args[*]}"
        return 0
    fi

    echo "[HF] Pushing Space bundle to Hugging Face..."
    local push_rc=0
    if [[ -n "$resolved_token" ]]; then
        echo "[HF] Authenticating with token from $token_source."
        HF_TOKEN="$resolved_token" HF_USERNAME="$HF_USERNAME" git -C "$HF_OUT_DIR" \
            -c credential.helper= \
            -c 'credential.helper=!f() { test "$1" = get && printf "username=%s\npassword=%s\n" "$HF_USERNAME" "$HF_TOKEN"; }; f' \
            push "${push_args[@]}" || push_rc=$?
    else
        git -C "$HF_OUT_DIR" push "${push_args[@]}" || push_rc=$?
    fi

    if (( push_rc != 0 )); then
        echo "[HF] ERROR: Push to Hugging Face Space failed (exit $push_rc)." >&2
        echo "  - Ensure your Hugging Face token has Write permissions (not Read-only):" >&2
        echo "      HF_TOKEN=<your_hf_write_token> ./push_all.sh --hf-only" >&2
        echo "  - If rejected due to remote commits, pull/rebase first:" >&2
        echo "      git -C \"$HF_OUT_DIR\" pull --rebase origin main" >&2
        return "$push_rc"
    fi

    echo "[HF] Push complete."
}

if ! $HF_ONLY; then
    push_github
fi

if ! $GITHUB_ONLY; then
    push_hf
fi
