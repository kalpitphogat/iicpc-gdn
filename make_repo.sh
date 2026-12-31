#!/usr/bin/env bash
# Fill the clean submission repository (PRIVATE until the deadline has passed): README, submission/, presentation/, kit/.
#   ./make_repo.sh "commit message"      run ./make_submission.sh first
set -euo pipefail
cd "$(dirname "$0")"
R=${CLEAN_REPO:-kalpitphogat/gdn-kernel-challenge}
[ "$(gh repo view "$R" --json visibility --jq .visibility)" = PRIVATE ] || { echo "$R is not private: stop"; exit 1; }
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
git clone -q "git@github.com:$R.git" "$D/r" 2>/dev/null
find "$D/r" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
cp -R dist/submission "$D/r/submission"; cp dist/README.md "$D/r/README.md"; cp technical_document.pdf technical_document.tex "$D/r/"
mkdir "$D/r/presentation"; cp presentation/presentation.pdf "$D/r/presentation/"
git archive HEAD kit | tar -x -C "$D/r"
# only what evaluate.py needs: the organizers have the rest of their handout
rm -rf "$D/r/kit/examples" "$D/r/kit/submission_template" "$D/r/kit/CODEBASE.md" "$D/r/kit/GDN_Kernel_Challenge.pdf" "$D/r/kit/profile_slots.py"
printf '__pycache__/\n.build/\nsubmission/score.json\n' > "$D/r/.gitignore"
cd "$D/r"
if grep -rnIlE "/Users/|user7|/home/|iiitb|hf_[A-Za-z]{20}|KGAT_" . --exclude-dir=.git; then echo "private details found: stop"; exit 1; fi
git add -A
git diff --cached --quiet && { echo "nothing new"; exit 0; }
git -c user.name=Kalpit -c user.email=kalpit.phogat@iiitb.ac.in commit -qm "$1"
git push -q origin HEAD:main
git log --format='%h %an %s'; git ls-files | wc -l
