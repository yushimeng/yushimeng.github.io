(function () {
  "use strict";

  /* ── 深浅色切换 ─────────────────────────────────────────
     data-theme 未设置时跟随系统；点击后写入 localStorage 固定下来。 */
  var root = document.documentElement;
  var toggle = document.getElementById("theme-toggle");

  function currentTheme() {
    var set = root.getAttribute("data-theme");
    if (set === "dark" || set === "light") return set;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  if (toggle) {
    toggle.addEventListener("click", function () {
      var next = currentTheme() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("theme", next); } catch (e) {}
    });
  }

  /* ── 移动端目录抽屉 ────────────────────────────────────── */
  var navBtn = document.getElementById("nav-toggle");
  var sidebar = document.getElementById("sidebar");

  if (navBtn && sidebar) {
    navBtn.addEventListener("click", function (e) {
      e.stopPropagation();
      var open = sidebar.classList.toggle("is-open");
      navBtn.setAttribute("aria-expanded", String(open));
    });
    document.addEventListener("click", function (e) {
      if (sidebar.classList.contains("is-open") && !sidebar.contains(e.target)) {
        sidebar.classList.remove("is-open");
        navBtn.setAttribute("aria-expanded", "false");
      }
    });
  }

  /* ── 宽表格加横向滚动容器，避免撑破正文 ────────────────── */
  document.querySelectorAll(".prose > table").forEach(function (table) {
    var wrap = document.createElement("div");
    wrap.className = "table-scroll";
    table.parentNode.insertBefore(wrap, table);
    wrap.appendChild(table);
  });

  /* ── 搜索 ──────────────────────────────────────────────── */
  var input = document.getElementById("search-input");
  var panel = document.getElementById("search-results");
  if (!input || !panel) return;

  var docs = null;
  var loading = false;
  var cats = {};
  document.querySelectorAll(".sidebar .side-link").forEach(function (a) {
    var m = a.getAttribute("href").match(/\/([^/]+)\/$/);
    var label = a.querySelector("span");
    if (m && label) cats[m[1]] = label.textContent.trim();
  });

  var indexUrl = (input.dataset.index || "");

  function load() {
    if (docs || loading) return Promise.resolve();
    loading = true;
    return fetch(indexUrl)
      .then(function (r) { return r.json(); })
      .then(function (data) { docs = data; loading = false; })
      .catch(function () { docs = []; loading = false; });
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  // 标题 > 所在分组/文件名 > 正文；多个词必须全部命中
  function score(doc, terms) {
    var title = doc.t.toLowerCase();
    var scope = (doc.s || "").toLowerCase();   // 分组名 + 标题
    var body = (doc.b || "").toLowerCase();
    var total = 0;
    for (var i = 0; i < terms.length; i++) {
      var t = terms[i];
      var s = 0;
      if (title === t) s += 100;
      else if (title.indexOf(t) === 0) s += 60;
      else if (title.indexOf(t) !== -1) s += 40;
      else if (scope.indexOf(t) !== -1) s += 25;   // 按目录名也能搜到
      if (body.indexOf(t) !== -1) s += 8;
      if (s === 0) return 0;          // 有词没命中，整条淘汰
      total += s;
    }
    return total;
  }

  function snippet(doc, term) {
    var body = doc.b || "";
    if (!body) return "";
    var at = body.toLowerCase().indexOf(term);
    var start = at < 0 ? 0 : Math.max(0, at - 40);
    var text = body.slice(start, start + 150);
    var html = escapeHtml((start > 0 ? "…" : "") + text + (body.length > start + 150 ? "…" : ""));
    if (at >= 0) {
      var re = new RegExp("(" + term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + ")", "ig");
      html = html.replace(re, "<mark>$1</mark>");
    }
    return html;
  }

  var active = -1;

  function render(results, query) {
    if (!results.length) {
      panel.innerHTML = '<p class="sr-empty">没有匹配「' + escapeHtml(query) + '」的文档</p>';
      panel.hidden = false;
      return;
    }
    var first = query.toLowerCase().split(/\s+/)[0];
    panel.innerHTML = results.map(function (d, i) {
      var cat = cats[d.c] || d.c;
      return '<a class="sr-item" href="' + d.u + '"' + (d.x ? ' target="_blank" rel="noopener"' : "") +
        ' data-i="' + i + '">' +
        '<span class="kind kind-' + escapeHtml(d.k) + '">' + escapeHtml(d.k) + "</span>" +
        '<span style="min-width:0;flex:1">' +
          '<span class="sr-title">' + escapeHtml(d.t) + "</span>" +
          '<span class="sr-snippet">' + snippet(d, first) + "</span>" +
        "</span>" +
        '<span class="sr-cat">' + escapeHtml(cat) + "</span>" +
        "</a>";
    }).join("");
    active = -1;
    panel.hidden = false;
  }

  function run() {
    var query = input.value.trim();
    if (!query) { panel.hidden = true; panel.innerHTML = ""; return; }

    load().then(function () {
      var terms = query.toLowerCase().split(/\s+/).filter(Boolean);
      var hits = [];
      for (var i = 0; i < docs.length; i++) {
        var s = score(docs[i], terms);
        if (s > 0) hits.push({ doc: docs[i], s: s });
      }
      hits.sort(function (a, b) { return b.s - a.s; });
      render(hits.slice(0, 12).map(function (h) { return h.doc; }), query);
    });
  }

  var timer;
  input.addEventListener("input", function () {
    clearTimeout(timer);
    timer = setTimeout(run, 110);
  });
  input.addEventListener("focus", function () { load(); if (input.value.trim()) run(); });

  input.addEventListener("keydown", function (e) {
    var items = panel.querySelectorAll(".sr-item");
    if (e.key === "Escape") { input.blur(); panel.hidden = true; return; }
    if (!items.length) return;

    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      items.forEach(function (el) { el.classList.remove("is-active"); });
      active = e.key === "ArrowDown"
        ? (active + 1) % items.length
        : (active - 1 + items.length) % items.length;
      items[active].classList.add("is-active");
      items[active].scrollIntoView({ block: "nearest" });
    } else if (e.key === "Enter") {
      var target = active >= 0 ? items[active] : items[0];
      if (target) { e.preventDefault(); target.click(); }
    }
  });

  document.addEventListener("click", function (e) {
    if (!e.target.closest("#search")) panel.hidden = true;
  });

  // "/" 聚焦搜索框
  document.addEventListener("keydown", function (e) {
    if (e.key === "/" && !/^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName)) {
      e.preventDefault();
      input.focus();
    }
  });
})();
