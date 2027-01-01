@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo  低资源RAG推理系统 - 一键上传到 GitHub
echo ============================================================
echo.
echo 请先在 https://github.com/new 新建一个空仓库（Public，不要勾选 README/.gitignore/license），
echo 然后复制仓库地址，形如：https://github.com/你的用户名/lowres-rag-final.git
echo.
set /p REPO_URL=请把仓库地址粘贴到这里，然后按回车：

if "%REPO_URL%"=="" (
  echo 没有输入地址，已退出。
  pause
  exit /b 1
)

where git >nul 2>nul
if errorlevel 1 (
  echo 未检测到 Git。请安装 Git for Windows（https://git-scm.com/download/win）后再运行本脚本。
  pause
  exit /b 1
)

if not exist ".git" (
  git init
  git branch -M main
  git config user.name "罗杨"
  git config user.email "202522110316@student.local"
  git add .
  git commit -m "低资源语言检索增强推理期末项目"
)
git remote remove origin >nul 2>nul
git remote add origin "%REPO_URL%"
git push -u origin main

if errorlevel 1 (
  echo.
  echo 上传失败。常见原因：
  echo 1) 仓库不是空仓库（新建时不要勾选 README、.gitignore、license）；
  echo 2) 没有登录 GitHub；请在弹出的登录窗口登录，或使用 GitHub Desktop 发布；
  echo 3) 仓库名或地址粘贴错误。
) else (
  echo.
  echo 上传成功！请把上面的仓库地址复制给助手，用于填写论文封面与附录。
)
pause
