# 上传到 GitHub

本地已完成：
- `git init`
- `git add` + `git commit`（Initial commit）

## 步骤

1. **在 GitHub 上新建仓库**
   - 打开 https://github.com/new
   - Repository name 填：`rna_folding_cs`（或你喜欢的名字）
   - 选 Public，**不要**勾选 “Add a README” （本地已有）
   - 创建仓库

2. **添加远程并推送**（在项目目录执行）：

```bash
cd /Users/chengyao/Code/rna_folding_cs

# 把 YOUR_USERNAME 换成你的 GitHub 用户名
git remote add origin https://github.com/YOUR_USERNAME/rna_folding_cs.git

git branch -M main
git push -u origin main
```

若使用 SSH：

```bash
git remote add origin git@github.com:YOUR_USERNAME/rna_folding_cs.git
git push -u origin main
```

3. 若推送时要求登录，使用 Personal Access Token（HTTPS）或配置 SSH key。
