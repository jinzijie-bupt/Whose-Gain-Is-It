(function () {
  "use strict";
  var root = document.documentElement;
  var REDUCED = /\brm\b/.test(root.className);
  function fmt(v) {
    var s = Math.abs(v).toFixed(2);
    return (v < 0 && s !== "0.00" ? "−" : "") + s;
  }
  function onView(node, cb, opts) {
    if (!("IntersectionObserver" in window)) { cb(true); return null; }
    var io = new IntersectionObserver(function (es) { es.forEach(function (e) { cb(e.isIntersecting, e); }); }, opts || {});
    io.observe(node);
    return io;
  }
  function tweenText(node, from, to, ms, dec, signed, delay, inout) {
    if (REDUCED) { node.textContent = signed ? fmt(to) : to.toFixed(dec); return; }
    var t0 = null;
    function step(ts) {
      if (t0 === null) t0 = ts + (delay || 0);
      var p = Math.max(0, Math.min(1, (ts - t0) / ms));
      var e = inout ? (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2) : 1 - Math.pow(1 - p, 3);
      var v = from + (to - from) * e;
      node.textContent = signed ? fmt(p === 1 ? to : v) : v.toFixed(dec);
      if (p < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  /* ------------------------------------------------------------ progress bar, sticky nav, scrollspy */
  var bar = document.querySelector(".progress span");
  var ticking = false;
  var pending = REDUCED ? [] : Array.prototype.slice.call(document.querySelectorAll(".reveal"));
  function onScroll() {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(function () {
      var h = document.documentElement.scrollHeight - window.innerHeight;
      if (bar) bar.style.transform = "scaleX(" + (h > 0 ? Math.min(1, window.scrollY / h) : 0) + ")";
      if (pending.length) {
        pending = pending.filter(function (n) {
          if (n.classList.contains("in")) return false;
          if (n.getBoundingClientRect().bottom < 0) { n.classList.add("in"); return false; }
          return true;
        });
      }
      ticking = false;
    });
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  var nav = document.getElementById("topnav");
  var hero = document.getElementById("top");
  if (nav && hero) {
    onView(hero, function (vis, e) {
      var past = !vis && e && e.boundingClientRect.top < 0;
      nav.classList.toggle("show", !!past);
    }, { threshold: 0 });
    var links = {};
    nav.querySelectorAll("a[href^='#']").forEach(function (a) { links[a.getAttribute("href").slice(1)] = a; });
    ["abstract", "findings", "procedure", "models", "bibtex-sec"].forEach(function (id) {
      var s = document.getElementById(id);
      if (!s) return;
      onView(s, function (vis) {
        if (!vis) return;
        Object.keys(links).forEach(function (k) { links[k].classList.toggle("on", k === id); });
      }, { rootMargin: "-45% 0px -50% 0px" });
    });
  }

  /* ------------------------------------------------------------ reveals and count-up */
  document.querySelectorAll(".reveal").forEach(function (n) {
    if (REDUCED) { n.classList.add("in"); return; }
    var io = onView(n, function (vis, e) {
      // reveal when it enters, or at once if the reader jumped past it
      if (vis || (e && e.boundingClientRect.top < 0)) { n.classList.add("in"); if (io) io.disconnect(); }
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.08 });
  });
  document.querySelectorAll(".count").forEach(function (n) {
    if (REDUCED) return;
    var to = parseFloat(n.getAttribute("data-to"));
    var dec = parseInt(n.getAttribute("data-dec"), 10) || 0;
    n.style.display = "inline-block";
    n.style.minWidth = n.textContent.length + "ch";
    n.textContent = (0).toFixed(dec);
    var io = onView(n, function (vis) {
      if (vis) { tweenText(n, 0, to, 1200, dec, false); if (io) io.disconnect(); }
    }, { threshold: 0.6 });
  });
  /* ------------------------------------------------------------ lightbox for paper figures */
  var dlg = document.getElementById("lightbox");
  if (dlg && typeof dlg.showModal === "function") {
    var lbImg = document.getElementById("lb-img"), lbCap = document.getElementById("lb-cap");
    var opener = null;
    document.querySelectorAll(".zoom").forEach(function (b) {
      b.addEventListener("click", function () {
        var im = b.querySelector("img");
        var cap = b.closest("figure") && b.closest("figure").querySelector("figcaption");
        lbImg.src = im.currentSrc || im.src;
        lbImg.alt = im.alt;
        lbCap.textContent = cap ? cap.textContent : "";
        opener = b;
        dlg.showModal();
      });
    });
    document.getElementById("lb-close").addEventListener("click", function () { dlg.close(); });
    dlg.addEventListener("click", function (e) { if (e.target === dlg) dlg.close(); });
    dlg.addEventListener("close", function () { if (opener) setTimeout(function () { opener.focus(); }, 0); });
  } else {
    document.querySelectorAll(".zoom").forEach(function (b) { b.style.cursor = "default"; });
  }

  /* ------------------------------------------------------------ BibTeX copy */
  var btn = document.getElementById("copy-bib");
  var bib = document.getElementById("bibtex");
  if (btn && bib) {
    var label = btn.querySelector("span");
    btn.addEventListener("click", function () {
      var text = bib.textContent;
      var done = function () {
        label.textContent = "Copied";
        setTimeout(function () { label.textContent = "Copy"; }, 1600);
      };
      function fallback() {
        var ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        try { if (!document.execCommand("copy")) throw Error(); done(); } catch (e) { label.textContent = "Select and copy"; }
        document.body.removeChild(ta);
      }
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done, fallback);
      else fallback();
    });
  }
})();
