#!/usr/bin/env bash
# Rehearse the diff locally; never use a participant's checkout, remote or hooks.
set -euo pipefail
umask 077
if ! [[ ( $# == 2 && $2 == --demonstration ) || ( $# == 3 && $2 == --profiles && $3 != -* ) ]]; then
    echo 'usage: bash scripts/rehearse_hiliftaeroml.sh PRIVATE_ROOT (--demonstration | --profiles DIR)' >&2
    exit 2
fi
root=$1
shift
shopt -s dotglob nullglob
one_child() {
    local dir=$1 expected=$2
    local children=("$dir"/*)
    [[ -d $dir && ! -L $dir && ${#children[@]} == 1 && ${children[0]} == "$dir/$expected" ]] || {
        echo 'Expected exactly one new result tree, without extra files or links.' >&2
        exit 2
    }
}
one_child "$root" submissions
one_child "$root/submissions" hiliftaeroml
results=$root/submissions/hiliftaeroml
entries=("$results"/*)
[[ ${#entries[@]} == 1 ]] || { echo 'Expected exactly one versioned result.' >&2; exit 2; }
id=${entries[0]##*/}
one_child "$results" "$id"
relative=submissions/hiliftaeroml/$id
pilot=(python -m reference.hiliftaeroml.pilot validate-closed)
"${pilot[@]}" "$root/$relative" "$@"
work=$(mktemp -d "${TMPDIR:-/tmp}/hilift-pr.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/repo" "$work/export"
local_git() {
    env -i HOME="$work" PATH="$PATH" GIT_CONFIG_NOSYSTEM=1 GIT_ALLOW_PROTOCOL= \
        git -C "$work/repo" -c core.hooksPath=/dev/null -c core.autocrlf=false "$@"
}
local_git init -q --template=
cp -R -- "$root/submissions" "$work/repo/"
local_git add -- submissions
local_git diff --cached --check
local_git diff --cached --name-status | awk -v prefix="$relative/" '
    $1 != "A" || index($2, prefix) != 1 {bad=1}
    END {if (!NR || bad) exit 1; print NR, "added files in", prefix}'
# Validate what a second checkout would receive, not just the source tree.
local_git checkout-index --all --prefix="$work/export/"
"${pilot[@]}" "$work/export/$relative" "$@"
echo 'Local one-directory rehearsal passed. No commit, remote, PR or approval.'
