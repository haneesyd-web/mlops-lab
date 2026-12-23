# How we work 
1. Never commit directly to `main`. 
2. Make a branch named `feature/<short-name>` (from `develop`, or from `main` for a small 
fix). 
3. Commit small and clear, with messages like `feat: add f1 metric` or `fix: handle empty 
data`. 
4. Open a pull request. At least one teammate reviews it. 
5. The CI check must be green before merging.