git add about.md
git commit -m "Add about.md"
git push -u origin add-about
gh pr create --fill
gh pr diff
gh pr merge --merge --delete-branch
git switch main
git pull
