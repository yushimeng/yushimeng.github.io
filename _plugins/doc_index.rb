require "shellwords"
require "time"

# 扫描 docs/ 目录，产出统一的文档索引，并为每个一级目录生成分类页。
#
# 约定：
#   docs/<分类>/…          一级目录名即分类 slug
#   docs/<分类>/<子目录>/…  可选的二级分组
# 分类的中文名、排序、说明写在 _data/categories.yml，缺省时用 slug 本身。
#
# 索引里的每一条 entry 都是一个可点开的东西：md 渲染成页面，
# pdf / html / 图片等原样提供下载或预览。
module DocSite
  DOCS_DIR = "docs".freeze

  # 扩展名 => 展示用的类型标签
  KINDS = {
    ".md" => "md", ".markdown" => "md",
    ".pdf" => "pdf",
    ".html" => "html", ".htm" => "html",
    ".png" => "img", ".jpg" => "img", ".jpeg" => "img", ".gif" => "img",
    ".svg" => "img", ".webp" => "img",
    ".txt" => "txt", ".csv" => "csv", ".json" => "json", ".yml" => "yaml",
    ".yaml" => "yaml", ".zip" => "zip", ".tar" => "zip", ".gz" => "zip",
    ".doc" => "doc", ".docx" => "doc", ".xls" => "xls", ".xlsx" => "xls",
    ".ppt" => "ppt", ".pptx" => "ppt",
  }.freeze

  # 不收进索引的文件
  SKIP_BASENAMES = %w[index README readme .DS_Store].freeze

  # 一次 git log 拿到全仓库每个文件的最近提交时间。
  # 用它当文档日期，比文件 mtime 靠谱 —— CI 上 checkout 出来的 mtime 全是构建时间。
  class GitDates
    def self.load(site)
      @map ||= begin
        map = {}
        out = `cd #{Shellwords.escape(site.source)} && git log --pretty=format:"\x01%cI" --name-only 2>/dev/null`
        current = nil
        out.each_line do |line|
          line = line.chomp
          next if line.empty?
          if line.start_with?("\x01")
            current = line[1..]
          elsif current
            map[line] ||= current   # git log 从新到旧，第一次出现即最近一次改动
          end
        end
        map
      end
    end

    def self.for(site, relative_path)
      raw = load(site)[relative_path.sub(%r{\A/}, "")]
      raw ? Time.parse(raw) : nil
    rescue StandardError
      nil
    end
  end

  class Generator < Jekyll::Generator
    safe true
    priority :low   # 要在 jekyll-optional-front-matter 把无 front matter 的 md 转成页面之后再跑

    def generate(site)
      @site = site
      @categories = site.data["categories"] || {}

      adopt_bare_markdown(site)   # 先把没写 front matter 的 .md 变成真正的页面

      entries = []
      entries.concat(page_entries(site))
      entries.concat(static_entries(site))

      entries.sort_by! { |e| [-e["timestamp"], e["title"].to_s] }

      site.data["doc_index"] = entries
      site.data["doc_categories"] = build_categories(entries)

      generate_category_pages(site)
    end

    private

    # 没有 front matter 的 .md 会被 Jekyll 当成静态文件原样拷贝。
    # 这里把它们接管过来变成正常页面，这样丢一个纯 markdown 文件进 docs/ 就能直接看。
    def adopt_bare_markdown(site)
      adopted = []

      site.static_files.each do |file|
        rel = file.relative_path.sub(%r{\A/}, "")
        next unless rel.start_with?("#{DOCS_DIR}/")
        next unless %w[.md .markdown].include?(File.extname(rel).downcase)

        dir = File.dirname(rel)
        page = Jekyll::PageWithoutAFile.new(site, site.source, dir, File.basename(rel))
        page.content = File.read(file.path, encoding: "utf-8")
        page.data["layout"] = "doc"
        site.pages << page
        adopted << file
      end

      site.static_files.reject! { |f| adopted.include?(f) }
    end

    # ── docs/ 下的 markdown 页面 ───────────────────────────────
    def page_entries(site)
      site.pages.filter_map do |page|
        rel = page.relative_path.sub(%r{\A/}, "")
        next unless rel.start_with?("#{DOCS_DIR}/")
        next unless %w[.md .markdown].include?(page.extname.downcase)
        next if SKIP_BASENAMES.include?(page.basename)

        slug, group = split_path(rel)
        next if slug.nil?

        title = page.data["title"].to_s.strip
        if title.empty?
          # 没写 front matter 时，用正文第一个标题当标题，并把它从正文里摘掉，
          # 免得页面上标题出现两次
          heading = leading_heading(page.content)
          if heading
            title = heading
            page.content = page.content.sub(/\A\s*\#{1,2}\s+.+?(\r?\n|\z)/, "")
          else
            title = humanize(page.basename)
          end
        end
        page.data["title"] = title
        page.data["category_slug"] = slug
        page.data["group"] = group

        date = page.data["date"] || GitDates.for(site, rel) || File.mtime(page.path)
        page.data["date"] = date

        {
          "title"     => title,
          "url"       => page.url,
          "kind"      => "md",
          "category"  => slug,
          "group"     => group,
          "date"      => date,
          "timestamp" => date.to_i,
          "external"  => false,
          "size"      => nil,
          "summary"   => page.data["description"].to_s.strip,
          "body"      => plain_text(page.content),
        }
      end
    end

    # ── docs/ 下的 pdf / html / 图片等原始文件 ─────────────────
    def static_entries(site)
      site.static_files.filter_map do |file|
        rel = file.relative_path.sub(%r{\A/}, "")
        next unless rel.start_with?("#{DOCS_DIR}/")

        basename = File.basename(rel, ".*")
        next if SKIP_BASENAMES.include?(basename)
        next if File.basename(rel).start_with?(".")

        slug, group = split_path(rel)
        next if slug.nil?

        ext = File.extname(rel).downcase
        date = GitDates.for(site, rel) || file.modified_time

        {
          "title"     => humanize(basename),
          "url"       => file.url,
          "kind"      => KINDS.fetch(ext, ext.delete(".")),
          "category"  => slug,
          "group"     => group,
          "date"      => date,
          "timestamp" => date.to_i,
          "external"  => true,          # 直接打开原始文件，不套站点布局
          "size"      => human_size(File.size(file.path)),
          "summary"   => "",
          "body"      => "",
        }
      end
    end

    # docs/tech/k8s/note.md -> ["tech", "k8s"]；docs/tech/note.md -> ["tech", nil]
    def split_path(rel)
      parts = rel.split("/")
      return [nil, nil] if parts.length < 3      # docs/<分类>/<文件>
      [parts[1], parts.length > 3 ? parts[2] : nil]
    end

    def build_categories(entries)
      counts = entries.group_by { |e| e["category"] }.transform_values(&:size)
      slugs = (counts.keys + @categories.keys).uniq

      slugs.map { |slug|
        meta = @categories[slug] || {}
        {
          "slug"  => slug,
          "name"  => meta["name"] || humanize(slug),
          "desc"  => meta["desc"].to_s,
          "order" => meta["order"] || 999,
          "count" => counts.fetch(slug, 0),
          "url"   => "/#{slug}/",
        }
      }.sort_by { |c| [c["order"], c["name"]] }
    end

    # 每个分类自动生成一个列表页，新建目录不用手写 index
    def generate_category_pages(site)
      site.data["doc_categories"].each do |cat|
        page = Jekyll::PageWithoutAFile.new(site, site.source, cat["slug"], "index.html")
        page.data.merge!(
          "layout"        => "category",
          "title"         => cat["name"],
          "description"   => cat["desc"],
          "category_slug" => cat["slug"],
          "sitemap"       => true,
        )
        page.content = ""
        site.pages << page
      end
    end

    # ── 小工具 ────────────────────────────────────────────────
    # 只认正文最开头的那个标题；中间的标题属于内容，不动
    def leading_heading(content)
      m = content.to_s[/\A\s*\#{1,2}\s+(.+?)\s*$/, 1]
      m if m && !m.empty?
    end

    # k8s_排障-记录 -> k8s 排障 记录；已经是中文/带空格的原样保留
    def humanize(name)
      name.sub(/\A\d{4}-\d{2}-\d{2}-/, "").tr("_", " ").tr("-", " ").strip
    end

    def plain_text(content)
      content.to_s
             .gsub(/```.*?```/m, " ")        # 代码块
             .gsub(/`[^`]*`/, " ")
             .gsub(/!\[[^\]]*\]\([^)]*\)/, " ")
             .gsub(/\[([^\]]*)\]\([^)]*\)/, '\1')
             .gsub(/<[^>]+>/, " ")
             .gsub(/[#>*_\-|]+/, " ")
             .gsub(/\s+/, " ")
             .strip[0, 2000]
    end

    def human_size(bytes)
      units = %w[B KB MB GB]
      value = bytes.to_f
      unit = 0
      while value >= 1024 && unit < units.length - 1
        value /= 1024
        unit += 1
      end
      format(unit.zero? ? "%d %s" : "%.1f %s", value, units[unit])
    end
  end
end
