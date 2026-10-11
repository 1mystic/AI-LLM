// UI chrome shared by every page: a custom dropdown for <select> elements and
// minimal overlay scrollbars (short thumb, shown on hover or while scrolling).
// Both are progressive enhancements: the native <select> stays in the DOM and
// keeps the value, so lab code that reads or sets `select.value` is unchanged.
(function () {
  "use strict";

  // ===================================================================
  // custom select
  // ===================================================================
  const CHEV = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 9l6 6 6-6"/></svg>`;
  const TICK = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12l5 5 9-10"/></svg>`;

  // programmatic `select.value = …` / `selectedIndex = …` keeps the button in sync
  for (const prop of ["value", "selectedIndex"]) {
    const d = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, prop);
    if (!d || !d.set) continue;
    Object.defineProperty(HTMLSelectElement.prototype, prop, {
      configurable: true, enumerable: d.enumerable,
      get() { return d.get.call(this); },
      set(v) { d.set.call(this, v); if (this._msel) this._msel.sync(); },
    });
  }

  let pop = null, backdrop = null, openFor = null, activeIdx = -1, typed = "", typedT = 0;
  const isSheet = () => window.matchMedia("(max-width: 600px)").matches;

  function labelFor(sel) {
    if (sel.getAttribute("aria-label")) return sel.getAttribute("aria-label");
    if (sel.id) { const l = document.querySelector(`label[for="${CSS.escape(sel.id)}"]`); if (l) return l.textContent.trim(); }
    const wrap = sel.closest("label"); if (wrap) return wrap.textContent.replace(sel.textContent, "").trim();
    let p = sel.previousElementSibling;
    while (p && !p.textContent.trim()) p = p.previousElementSibling;
    if (p && p.tagName !== "SELECT" && p.textContent.length < 60) return p.textContent.trim();
    const card = sel.closest(".control-card"); if (card && card.querySelector("h3")) return card.querySelector("h3").textContent.trim();
    return "choose";
  }

  function enhance(sel) {
    if (sel._msel || sel.multiple || sel.size > 1 || sel.closest("[data-native-select]")) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "msel-btn";
    btn.setAttribute("aria-haspopup", "listbox");
    btn.setAttribute("aria-expanded", "false");
    btn.innerHTML = `<span class="msel-val"></span><span class="msel-chev">${CHEV}</span>`;
    // compact selects (player speed etc.) keep their compact size
    if (sel.closest(".player-meta, .btn-row, .stage-toolbar, .legend")) btn.classList.add("compact");
    sel.classList.add("msel-native");
    sel.tabIndex = -1;
    sel.setAttribute("aria-hidden", "true");
    sel.after(btn);
    const api = {
      btn,
      sync() {
        const o = sel.options[sel.selectedIndex];
        btn.querySelector(".msel-val").textContent = o ? o.textContent : "–";
        btn.disabled = sel.disabled;
        btn.setAttribute("aria-label", `${labelFor(sel)}: ${o ? o.textContent : "none"}`);
        if (openFor === sel) render();
      },
    };
    sel._msel = api;
    api.sync();
    btn.addEventListener("click", () => (openFor === sel ? close() : open(sel)));
    btn.addEventListener("keydown", (e) => {
      if (["ArrowDown", "ArrowUp", "Enter", " "].includes(e.key) && openFor !== sel) { e.preventDefault(); e.stopPropagation(); open(sel); }
    });
    new MutationObserver(() => api.sync()).observe(sel, { childList: true, subtree: true, attributes: true, attributeFilter: ["disabled", "selected", "label"] });
  }

  function items() { return openFor ? [...openFor.options] : []; }

  function render() {
    const sel = openFor;
    if (!sel || !pop) return;
    const list = pop.querySelector(".msel-list");
    list.innerHTML = "";
    let lastGroup = null;
    [...sel.options].forEach((o, i) => {
      const g = o.parentElement && o.parentElement.tagName === "OPTGROUP" ? o.parentElement : null;
      if (g !== lastGroup && g) { const h = document.createElement("div"); h.className = "msel-group"; h.textContent = g.label; list.appendChild(h); }
      lastGroup = g;
      const it = document.createElement("div");
      it.className = "msel-opt" + (i === sel.selectedIndex ? " selected" : "") + (i === activeIdx ? " active" : "") + (o.disabled ? " disabled" : "");
      it.setAttribute("role", "option");
      it.setAttribute("aria-selected", String(i === sel.selectedIndex));
      it.id = "msel-opt-" + i;
      it.dataset.i = i;
      it.innerHTML = `<span class="msel-tick">${i === sel.selectedIndex ? TICK : ""}</span><span class="msel-txt"></span>`;
      it.querySelector(".msel-txt").textContent = o.textContent;
      list.appendChild(it);
    });
    list.setAttribute("aria-activedescendant", activeIdx >= 0 ? "msel-opt-" + activeIdx : "");
  }

  function place() {
    if (!openFor || !pop) return;
    const btn = openFor._msel.btn;
    if (isSheet()) { pop.classList.add("sheet"); pop.style.cssText = ""; return; }
    pop.classList.remove("sheet");
    const r = btn.getBoundingClientRect();
    const vh = window.innerHeight, vw = window.innerWidth;
    pop.style.minWidth = Math.max(160, r.width) + "px";
    pop.style.maxWidth = Math.min(360, vw - 16) + "px";
    const below = vh - r.bottom - 34, above = r.top - 70;
    const ph = Math.min(pop.querySelector(".msel-list").scrollHeight + 10, 300);
    const up = ph > below && above > below;
    pop.style.maxHeight = Math.max(120, Math.min(300, up ? above : below)) + "px";
    const left = Math.min(Math.max(8, r.left), vw - pop.offsetWidth - 8);
    pop.style.left = left + "px";
    pop.style.top = up ? "" : r.bottom + 4 + "px";
    pop.style.bottom = up ? vh - r.top + 4 + "px" : "";
    pop.classList.toggle("up", up);
  }

  function scrollActive() {
    const el = pop && pop.querySelector(".msel-opt.active");
    if (el) el.scrollIntoView({ block: "nearest" });
  }

  function open(sel) {
    close(true);
    openFor = sel;
    activeIdx = sel.selectedIndex;
    if (!pop) {
      pop = document.createElement("div");
      pop.className = "msel-pop";
      pop.innerHTML = `<div class="msel-title"></div><div class="msel-list" role="listbox" tabindex="-1"></div>`;
      backdrop = document.createElement("div");
      backdrop.className = "msel-backdrop";
      backdrop.addEventListener("click", () => close());
      pop.addEventListener("click", (e) => {
        const it = e.target.closest(".msel-opt");
        if (it && !it.classList.contains("disabled")) choose(+it.dataset.i);
      });
      pop.addEventListener("mousemove", (e) => {
        const it = e.target.closest(".msel-opt");
        if (it && +it.dataset.i !== activeIdx) { activeIdx = +it.dataset.i; pop.querySelectorAll(".msel-opt.active").forEach((n) => n.classList.remove("active")); it.classList.add("active"); }
      });
      pop.addEventListener("keydown", onKey);
    }
    pop.querySelector(".msel-title").textContent = labelFor(sel);
    pop.querySelector(".msel-list").setAttribute("aria-label", labelFor(sel));
    document.body.append(backdrop, pop);
    backdrop.classList.toggle("on", isSheet());
    render();
    place();
    requestAnimationFrame(() => { if (pop) pop.classList.add("show"); });
    sel._msel.btn.setAttribute("aria-expanded", "true");
    sel._msel.btn.classList.add("open");
    pop.querySelector(".msel-list").focus({ preventScroll: true });
    scrollActive();
  }

  function close(silent) {
    if (!openFor) return;
    const btn = openFor._msel.btn;
    btn.setAttribute("aria-expanded", "false");
    btn.classList.remove("open");
    openFor = null;
    if (pop) { pop.classList.remove("show"); pop.remove(); }
    if (backdrop) backdrop.remove();
    if (!silent) btn.focus({ preventScroll: true });
  }

  function choose(i) {
    const sel = openFor;
    if (!sel) return;
    const changed = sel.selectedIndex !== i;
    sel.selectedIndex = i;
    close();
    if (changed) {
      sel.dispatchEvent(new Event("input", { bubbles: true }));
      sel.dispatchEvent(new Event("change", { bubbles: true }));
    }
  }

  function move(d) {
    const opts = items();
    if (!opts.length) return;
    let i = activeIdx;
    for (let k = 0; k < opts.length; k++) {
      i = d === "first" ? k : d === "last" ? opts.length - 1 - k : (i + d + opts.length) % opts.length;
      if (!opts[i].disabled) break;
    }
    activeIdx = i;
    render();
    scrollActive();
  }

  function onKey(e) {
    if (!openFor) return;
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); }
    else if (e.key === "ArrowDown") { e.preventDefault(); move(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); move(-1); }
    else if (e.key === "Home") { e.preventDefault(); move("first"); }
    else if (e.key === "End") { e.preventDefault(); move("last"); }
    else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); if (activeIdx >= 0 && !openFor.options[activeIdx].disabled) choose(activeIdx); }
    else if (e.key === "Tab") close();
    else if (e.key.length === 1) {
      clearTimeout(typedT); typed += e.key.toLowerCase(); typedT = setTimeout(() => (typed = ""), 600);
      const i = items().findIndex((o) => o.textContent.trim().toLowerCase().startsWith(typed));
      if (i >= 0) { activeIdx = i; render(); scrollActive(); }
    }
    e.stopPropagation(); // keep lab shortcuts (space, arrows) out of the list
  }

  document.addEventListener("pointerdown", (e) => {
    if (openFor && pop && !pop.contains(e.target) && !openFor._msel.btn.contains(e.target) && !(backdrop && backdrop.contains(e.target))) close(true);
  }, true);
  window.addEventListener("resize", () => { if (openFor) place(); });
  document.addEventListener("scroll", (e) => { if (openFor && pop && !pop.contains(e.target) && !isSheet()) close(true); }, true);
  window.addEventListener("hashchange", () => close(true));

  function scan(root) {
    if (root.nodeType !== 1) return;
    if (root.tagName === "SELECT") enhance(root);
    else root.querySelectorAll && root.querySelectorAll("select").forEach(enhance);
  }
  const start = () => {
    scan(document.body);
    new MutationObserver((ms) => { for (const m of ms) m.addedNodes.forEach(scan); }).observe(document.body, { childList: true, subtree: true });
  };

  // ===================================================================
  // overlay scrollbars: short thumb, appear on hover near the edge or while
  // scrolling; the wheel / trackpad scroll the container as usual.
  // ===================================================================
  function initScrollbars() {
    if (!window.matchMedia("(hover: hover) and (pointer: fine)").matches) return;
    document.documentElement.classList.add("oscroll-on");
    const bar = document.createElement("div");
    bar.className = "oscroll";
    bar.setAttribute("aria-hidden", "true");
    bar.innerHTML = `<div class="oscroll-thumb"></div>`;
    document.body.appendChild(bar);
    const thumb = bar.firstChild;
    const M = 8, MIN = 26, MAX = 56;
    let cur = null, hideT = 0, drag = null, near = false, raf = 0, geo = null;

    const scrollable = (el) => {
      if (el.scrollHeight <= el.clientHeight + 2) return false;
      const oy = getComputedStyle(el).overflowY;
      return oy === "auto" || oy === "scroll";
    };
    const find = (t) => {
      for (let e = t; e && e.nodeType === 1 && e !== document.documentElement; e = e.parentElement) {
        if (e === bar) return cur;
        if (scrollable(e)) return e;
      }
      return null;
    };
    function layout() {
      if (!cur || !cur.isConnected) { bar.classList.remove("show", "near"); return; }
      const r = cur.getBoundingClientRect();
      const top = Math.max(r.top, 0), bottom = Math.min(r.bottom, window.innerHeight);
      const trackH = bottom - top - 2 * M;
      const ch = cur.clientHeight, sh = cur.scrollHeight, max = sh - ch;
      if (trackH < 40 || max <= 1) { bar.classList.remove("show", "near"); return; }
      const th = Math.max(MIN, Math.min(MAX, (trackH * ch) / sh));
      const t = (trackH - th) * (cur.scrollTop / max);
      geo = { trackH, th, max };
      bar.style.left = r.right - 13 + "px";
      bar.style.top = top + M + "px";
      bar.style.height = trackH + "px";
      thumb.style.height = th + "px";
      thumb.style.transform = `translateY(${t}px)`;
    }
    const frame = () => { if (raf) return; raf = requestAnimationFrame(() => { raf = 0; layout(); }); };
    function show(strong) {
      layout();
      bar.classList.add("show");
      bar.classList.toggle("near", !!strong || near || !!drag);
      clearTimeout(hideT);
      if (!drag && !near) hideT = setTimeout(() => bar.classList.remove("show", "near"), 900);
    }

    document.addEventListener("scroll", (e) => {
      const t = e.target;
      if (t === document || t.nodeType !== 1 || t.classList.contains("msel-list")) return;
      if (!scrollable(t)) return;
      // only follow a scroll the pointer is over (or the one being dragged)
      if (cur !== t && !drag) { if (!t.matches(":hover")) return; cur = t; }
      show(false);
    }, true);

    document.addEventListener("mousemove", (e) => {
      if (drag) return;
      const s = e.target === bar || e.target === thumb ? cur : find(e.target);
      if (s !== cur) { cur = s; if (!cur) { near = false; bar.classList.remove("show", "near"); return; } }
      if (!cur) return;
      const r = cur.getBoundingClientRect();
      const wasNear = near;
      near = e.clientX >= r.right - 18 && e.clientX <= r.right + 2;
      if (near) { clearTimeout(hideT); layout(); bar.classList.add("show", "near"); }
      else if (wasNear) show(false);
    }, { passive: true });
    document.addEventListener("mouseleave", () => { near = false; if (!drag) bar.classList.remove("show", "near"); });

    thumb.addEventListener("pointerdown", (e) => {
      if (!cur || !geo) return;
      e.preventDefault(); e.stopPropagation();
      drag = { y: e.clientY, st: cur.scrollTop, ...geo };
      thumb.setPointerCapture(e.pointerId);
      bar.classList.add("drag", "show", "near");
    });
    thumb.addEventListener("pointermove", (e) => {
      if (!drag || !cur) return;
      const k = drag.max / Math.max(1, drag.trackH - drag.th);
      cur.scrollTop = drag.st + (e.clientY - drag.y) * k;
      frame();
    });
    const endDrag = () => { if (!drag) return; drag = null; bar.classList.remove("drag"); show(false); };
    thumb.addEventListener("pointerup", endDrag);
    thumb.addEventListener("pointercancel", endDrag);
    // click on the track pages towards the click
    bar.addEventListener("pointerdown", (e) => {
      if (e.target !== bar || !cur || !geo) return;
      const r = thumb.getBoundingClientRect();
      cur.scrollBy({ top: (e.clientY < r.top ? -1 : 1) * cur.clientHeight * 0.85, behavior: "smooth" });
    });
    window.addEventListener("resize", frame);
    window.addEventListener("hashchange", () => { cur = null; bar.classList.remove("show", "near"); });
  }

  const boot = () => { start(); initScrollbars(); };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
