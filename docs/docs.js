(() => {
  // 1. Copy buttons (both install-command [data-copy] and .code-block copy buttons)
  async function copyText(text, button) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.append(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    const previous = button.textContent;
    button.textContent = "Copied";
    window.setTimeout(() => { button.textContent = previous; }, 1300);
  }

  document.querySelectorAll("[data-copy]").forEach((btn) => {
    btn.addEventListener("click", () => copyText(btn.dataset.copy, btn));
  });

  document.querySelectorAll(".code-block").forEach((block) => {
    const btn = block.querySelector(".code-copy-btn");
    const code = block.querySelector("pre code");
    if (!btn || !code) return;
    btn.addEventListener("click", () => copyText(code.innerText, btn));
  });

  // 2. Permalink anchors on headings (prefer parent section id for canonical h2 URLs)
  document.querySelectorAll(".doc-section h2[id], .doc-section h3[id]").forEach((heading) => {
    const section = heading.tagName === "H2" ? heading.closest("section[id]") : null;
    const targetId = (section && section.id) || heading.id;
    const link = document.createElement("a");
    link.className = "anchor-link";
    link.href = `#${targetId}`;
    link.setAttribute("aria-label", `Link to ${heading.textContent.trim()}`);
    link.textContent = "#";
    heading.append(link);
  });

  // 3. Interactive tabbed code panels
  document.querySelectorAll(".tab-group").forEach((group) => {
    const tabs = Array.from(group.querySelectorAll('[role="tab"]'));
    const panels = Array.from(group.querySelectorAll('[role="tabpanel"]'));

    function activate(tab) {
      for (const t of tabs) {
        const active = t === tab;
        t.setAttribute("aria-selected", active ? "true" : "false");
        t.tabIndex = active ? 0 : -1;
      }
      for (const p of panels) {
        p.hidden = p.id !== tab.getAttribute("aria-controls");
      }
    }

    tabs.forEach((tab, idx) => {
      tab.addEventListener("click", () => activate(tab));
      tab.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") {
          e.preventDefault();
          const next = tabs[(idx + 1) % tabs.length];
          activate(next);
          next.focus();
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
          activate(prev);
          prev.focus();
        }
      });
    });
  });

  // 4. Mobile sidebar drawer
  const sidebar = document.getElementById("docs-sidebar");
  const backdrop = document.getElementById("docs-sidebar-backdrop");
  const toggleBtn = document.getElementById("toc-toggle");

  function setDrawerOpen(open) {
    if (!sidebar || !backdrop || !toggleBtn) return;
    sidebar.classList.toggle("open", open);
    backdrop.classList.toggle("open", open);
    toggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      setDrawerOpen(!sidebar.classList.contains("open"));
    });
  }
  if (backdrop) {
    backdrop.addEventListener("click", () => setDrawerOpen(false));
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      setDrawerOpen(false);
    }
  });

  // 5. Sidebar search filter & keyboard shortcut '/'
  const searchInput = document.getElementById("docs-search");
  const clearBtn = document.getElementById("docs-search-clear");
  const kbdHint = document.getElementById("docs-search-kbd");
  const statusEl = document.getElementById("docs-search-status");
  const navGroups = Array.from(document.querySelectorAll(".docs-nav-group"));
  const navLinks = Array.from(document.querySelectorAll(".docs-nav-list a"));

  navLinks.forEach((link) => {
    link.addEventListener("click", () => setDrawerOpen(false));
  });

  function filterSidebar() {
    if (!searchInput) return;
    const q = searchInput.value.trim().toLowerCase();
    if (clearBtn) clearBtn.classList.toggle("visible", q.length > 0);
    if (kbdHint) kbdHint.style.display = q.length > 0 ? "none" : "";

    let shown = 0;
    for (const group of navGroups) {
      const items = Array.from(group.querySelectorAll(".docs-nav-list li"));
      let groupShown = 0;
      for (const li of items) {
        const a = li.querySelector("a");
        const hay = `${a.textContent} ${a.dataset.keywords || ""}`.toLowerCase();
        const match = !q || hay.includes(q);
        li.hidden = !match;
        if (match) {
          groupShown++;
          shown++;
        }
      }
      group.hidden = groupShown === 0;
    }

    if (statusEl) {
      statusEl.textContent = q
        ? (shown === 0 ? `No topics matching "${searchInput.value.trim()}".` : `${shown} matching topic${shown === 1 ? "" : "s"}`)
        : "";
    }
  }

  if (searchInput) {
    searchInput.addEventListener("input", filterSidebar);
    searchInput.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        searchInput.value = "";
        filterSidebar();
        searchInput.blur();
      } else if (e.key === "Enter") {
        const firstVisible = navLinks.find((a) => !a.parentElement.hidden);
        if (firstVisible) {
          firstVisible.click();
          window.location.hash = firstVisible.getAttribute("href");
        }
      }
    });
  }

  if (clearBtn && searchInput) {
    clearBtn.addEventListener("click", () => {
      searchInput.value = "";
      filterSidebar();
      searchInput.focus();
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = document.activeElement && document.activeElement.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (!searchInput) return;
    e.preventDefault();
    setDrawerOpen(true);
    searchInput.focus();
  });

  // 6. Scrollspy for sidebar TOC
  const linkById = new Map();
  navLinks.forEach((a) => {
    const href = a.getAttribute("href") || "";
    if (href.startsWith("#")) linkById.set(href.slice(1), a);
  });

  const targets = Array.from(linkById.keys())
    .map((id) => document.getElementById(id))
    .filter(Boolean);

  function setActiveLink(id) {
    let activeLink = null;
    navLinks.forEach((a) => {
      const match = a.getAttribute("href") === `#${id}`;
      a.classList.toggle("active", match);
      if (match) activeLink = a;
    });
    if (activeLink && sidebar && window.innerWidth > 1040) {
      const sRect = sidebar.getBoundingClientRect();
      const lRect = activeLink.getBoundingClientRect();
      if (lRect.top < sRect.top + 80 || lRect.bottom > sRect.bottom - 40) {
        activeLink.scrollIntoView({ block: "nearest" });
      }
    }
  }

  if ("IntersectionObserver" in window && targets.length > 0) {
    let currentId = targets[0].id;
    const visibleSet = new Set();

    const observer = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) visibleSet.add(entry.target.id);
        else visibleSet.delete(entry.target.id);
      }
      if (visibleSet.size > 0) {
        for (const t of targets) {
          if (visibleSet.has(t.id)) {
            currentId = t.id;
            break;
          }
        }
        setActiveLink(currentId);
      }
    }, { rootMargin: "-82px 0px -68% 0px", threshold: 0 });

    targets.forEach((t) => observer.observe(t));
    if (window.location.hash && linkById.has(window.location.hash.slice(1))) {
      setActiveLink(window.location.hash.slice(1));
    } else {
      setActiveLink(targets[0].id);
    }
  }

  // 7. Interactive Public API Reference filter
  const apiTable = document.getElementById("api-ref-table");
  if (apiTable) {
    const apiRows = Array.from(apiTable.querySelectorAll("tbody tr"));
    const pillBtns = Array.from(document.querySelectorAll(".api-pill-btn"));
    const apiSearch = document.getElementById("api-search");
    const apiCount = document.getElementById("api-count");
    let selectedPkg = "all";

    function filterApi() {
      const q = apiSearch ? apiSearch.value.trim().toLowerCase() : "";
      let shown = 0;
      for (const row of apiRows) {
        const pkg = row.dataset.pkg || "";
        const pkgOk = selectedPkg === "all" || pkg === selectedPkg;
        const textOk = !q || row.textContent.toLowerCase().includes(q);
        const visible = pkgOk && textOk;
        row.hidden = !visible;
        if (visible) shown++;
      }
      if (apiCount) {
        apiCount.textContent = `Showing ${shown} of ${apiRows.length} public types`;
      }
    }

    pillBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedPkg = btn.dataset.pkg;
        pillBtns.forEach((b) => b.classList.toggle("active", b === btn));
        filterApi();
      });
    });

    if (apiSearch) {
      apiSearch.addEventListener("input", filterApi);
    }
    filterApi();
  }
})();
