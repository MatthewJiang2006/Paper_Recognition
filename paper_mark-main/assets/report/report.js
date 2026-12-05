/* PaperMark 对照校对页 —— 交互
 * 1) KaTeX 渲染数学
 * 2) 点左侧页码框跳转到右侧对应页；滚动右侧时反向高亮左侧框
 * 3) 渲染/源码切换，图片灯箱放大
 */
(function () {
  "use strict";

  function renderMath() {
    if (typeof renderMathInElement !== "function") {
      document.documentElement.classList.add("no-katex");
      return;
    }
    document.querySelectorAll(".transcript, .meta").forEach(function (el) {
      try {
        renderMathInElement(el, {
          delimiters: [
            { left: "$$", right: "$$", display: true },
            { left: "\\[", right: "\\]", display: true },
            { left: "$", right: "$", display: false },
            { left: "\\(", right: "\\)", display: false }
          ],
          throwOnError: false,
          strict: false,
          errorColor: "#d24a4a",
          trust: false
        });
      } catch (err) {
        console.warn("KaTeX 渲染失败：", err);
      }
    });
  }

  function setupPageLinks() {
    var boxes = Array.prototype.slice.call(document.querySelectorAll(".pgbox"));
    var sections = Array.prototype.slice.call(document.querySelectorAll(".section[data-page]"));

    boxes.forEach(function (box) {
      box.addEventListener("click", function () {
        var target = document.getElementById("page-" + box.dataset.page);
        if (target) {
          target.scrollIntoView({ behavior: "smooth", block: "start" });
          flash(target);
        }
      });
    });

    if (!sections.length) return;

    // 用滚动位置判断当前页，比 IntersectionObserver 更稳（页很长时不会漏）
    var ticking = false;
    function sync() {
      ticking = false;
      var offset = window.innerHeight * 0.28;
      var current = sections[0];
      sections.forEach(function (sec) {
        if (sec.getBoundingClientRect().top <= offset) current = sec;
      });
      boxes.forEach(function (b) {
        b.classList.toggle("active", b.dataset.page === current.dataset.page);
      });
    }
    window.addEventListener("scroll", function () {
      if (!ticking) {
        ticking = true;
        window.requestAnimationFrame(sync);
      }
    }, { passive: true });
    sync();
  }

  function flash(el) {
    el.classList.add("hl");
    setTimeout(function () { el.classList.remove("hl"); }, 1200);
  }

  function setupTabs() {
    document.querySelectorAll(".section-head .tabs").forEach(function (tabs) {
      var section = tabs.closest(".section");
      tabs.addEventListener("click", function (ev) {
        var btn = ev.target.closest("button[data-mode]");
        if (!btn) return;
        var mode = btn.dataset.mode;
        section.classList.toggle("src", mode === "src");
        tabs.querySelectorAll("button").forEach(function (b) {
          b.classList.toggle("on", b.dataset.mode === mode);
        });
      });
    });
  }

  function setupLightbox() {
    var lb = document.querySelector(".lightbox");
    if (!lb) return;
    var img = lb.querySelector("img");
    document.querySelectorAll("[data-zoom]").forEach(function (src) {
      src.addEventListener("click", function () {
        img.src = src.dataset.zoom;
        img.style.width = src.dataset.zoomWidth || "";
        lb.classList.add("on");
      });
    });
    lb.addEventListener("click", function () { lb.classList.remove("on"); img.removeAttribute("src"); });
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape") lb.classList.remove("on");
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    setupTabs();
    setupPageLinks();
    setupLightbox();
    renderMath();
  });
})();
