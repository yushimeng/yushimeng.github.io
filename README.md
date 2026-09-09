# yushimeng 的个人文档库

一个 Jekyll 静态站点，用来存放和浏览个人的 Markdown 笔记、PDF、HTML 等文档。
构建与发布由 GitHub Actions 自动完成，push 到 `master` 即上线。

线上地址：<https://yushimeng.github.io>

## 加文档

把文件丢进 `docs/` 下的分类目录，`git push` 即可：

```bash
cp ~/Downloads/架构评审.pdf docs/tech/
echo "# K3s 排障记录" > docs/tech/k3s-排障.md
git add -A && git commit -m "add docs" && git push
```

- **Markdown** 会渲染成站内页面。front matter 全部可选，不写也能正常收录：
  标题取自文件里第一个 `#`，日期取自 git 最近一次提交时间。
- **PDF / HTML / 图片 / 表格 / 压缩包** 等原样收录，点击在新标签页打开。

## 目录结构

```
docs/
  tech/            分类（一级目录）→ 自动生成 /tech/ 列表页
    k8s/           可选的二级分组 → 在列表页里单独成组
      网络排查.md
    架构评审.pdf
  personal/
  hobby/
_data/categories.yml   分类的中文名、说明与排序
_plugins/doc_index.rb  扫描 docs/ 生成索引与分类页
_layouts/ _includes/   模板
assets/                样式与脚本
```

新建分类只要 `mkdir docs/<名字>`，站点会自动生成对应列表页；
想给它中文名和排序，在 `_data/categories.yml` 里补一条。

## 本地预览

```bash
bundle install
bundle exec jekyll serve
```

打开 <http://localhost:4000>。改内容会自动重建；改 `_config.yml` 或 `_plugins/` 需要重启。

## 站点信息

标题、副标题、描述、GitHub 用户名、邮箱都在 `_config.yml` 顶部。

## 许可

模板部分源自 [Mediumish](https://www.wowthemes.net/mediumish-free-jekyll-template/)（MIT），现已完全重写。
