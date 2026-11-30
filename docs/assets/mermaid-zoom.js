// Expand rendered Mermaid diagrams without rerunning Mermaid or duplicating SVG IDs.
(function () {
  "use strict";

  var state = window.__mltreelibMermaidZoom || {
    active: null,
    dialog: null,
    initialized: false,
    observer: null,
  };
  window.__mltreelibMermaidZoom = state;

  var supportsModalDialog = function () {
    var dialog = document.createElement("dialog");
    return typeof dialog.showModal === "function";
  };

  var clamp = function (value, low, high) {
    return Math.min(high, Math.max(low, value));
  };

  function svgSize(svg) {
    var viewBox = svg.viewBox && svg.viewBox.baseVal;
    if (viewBox && viewBox.width > 0 && viewBox.height > 0) {
      return { width: viewBox.width, height: viewBox.height };
    }
    var width = Number.parseFloat(svg.getAttribute("width"));
    var height = Number.parseFloat(svg.getAttribute("height"));
    var rect = svg.getBoundingClientRect();
    return {
      width: width > 0 ? width : rect.width || 300,
      height: height > 0 ? height : rect.height || 150,
    };
  }

  function createDialog() {
    if (state.dialog) return state.dialog;
    var dialog = document.createElement("dialog");
    dialog.className = "mermaid-zoom-dialog";
    dialog.setAttribute("aria-labelledby", "mermaid-zoom-title");
    dialog.innerHTML =
      '<div class="mermaid-zoom-header">' +
      '<strong id="mermaid-zoom-title">Expanded Mermaid diagram</strong>' +
      '<div class="mermaid-zoom-controls" role="toolbar" aria-label="Diagram controls">' +
      '<button type="button" data-mermaid-action="zoom-out" aria-label="Zoom out">−</button>' +
      '<button type="button" data-mermaid-action="reset">Reset</button>' +
      '<button type="button" data-mermaid-action="zoom-in" aria-label="Zoom in">+</button>' +
      '<button type="button" data-mermaid-action="fit">Fit</button>' +
      '<button type="button" data-mermaid-action="close" aria-label="Close expanded diagram">Close</button>' +
      "</div></div>" +
      '<div class="mermaid-zoom-viewport" tabindex="0" aria-label="Expanded Mermaid diagram viewport. Use arrow keys to pan." aria-keyshortcuts="ArrowUp ArrowDown ArrowLeft ArrowRight"></div>';
    document.body.appendChild(dialog);
    state.dialog = dialog;

    dialog.addEventListener("cancel", function (event) {
      event.preventDefault();
      closeViewer(true);
    });
    dialog.addEventListener("close", function () {
      if (state.active) closeViewer(false);
    });
    dialog.querySelectorAll("[data-mermaid-action]").forEach(function (button) {
      button.addEventListener("click", function () {
        var action = button.getAttribute("data-mermaid-action");
        if (action === "close") return closeViewer(true);
        if (!state.active) return;
        if (action === "fit") return fitDiagram();
        if (action === "reset") return resetDiagram();
        zoomDiagram(action === "zoom-in" ? 1.25 : 0.8);
      });
    });

    var viewport = dialog.querySelector(".mermaid-zoom-viewport");
    viewport.addEventListener("wheel", function (event) {
      if (!state.active) return;
      event.preventDefault();
      var rect = viewport.getBoundingClientRect();
      zoomDiagram(event.deltaY < 0 ? 1.1 : 0.9, event.clientX - rect.left, event.clientY - rect.top);
    }, { passive: false });
    viewport.addEventListener("keydown", function (event) {
      if (!state.active) return;
      var step = event.shiftKey ? 64 : 32;
      if (event.key === "ArrowLeft") state.active.x -= step;
      else if (event.key === "ArrowRight") state.active.x += step;
      else if (event.key === "ArrowUp") state.active.y -= step;
      else if (event.key === "ArrowDown") state.active.y += step;
      else return;
      event.preventDefault();
      applyTransform();
    });
    viewport.addEventListener("pointerdown", function (event) {
      if (!state.active || event.button > 0) return;
      state.active.pointer = {
        id: event.pointerId,
        x: event.clientX,
        y: event.clientY,
        panX: state.active.x,
        panY: state.active.y,
      };
      try { viewport.setPointerCapture(event.pointerId); } catch (error) { /* Synthetic test events have no capture target. */ }
      state.active.svg.classList.add("mermaid-zoom-panning");
    });
    viewport.addEventListener("pointermove", function (event) {
      var pointer = state.active && state.active.pointer;
      if (!pointer || pointer.id !== event.pointerId) return;
      state.active.x = pointer.panX + event.clientX - pointer.x;
      state.active.y = pointer.panY + event.clientY - pointer.y;
      applyTransform();
    });
    ["pointerup", "pointercancel"].forEach(function (type) {
      viewport.addEventListener(type, function (event) {
        if (!state.active || !state.active.pointer || state.active.pointer.id !== event.pointerId) return;
        state.active.pointer = null;
        state.active.svg.classList.remove("mermaid-zoom-panning");
      });
    });
    return dialog;
  }

  function applyTransform() {
    var active = state.active;
    if (!active) return;
    active.svg.setAttribute("transform", "translate(" + active.x + ", " + active.y + ") scale(" + active.zoom + ")");
  }

  function fitDiagram() {
    var active = state.active;
    if (!active) return;
    var viewport = state.dialog.querySelector(".mermaid-zoom-viewport");
    active.zoom = clamp(Math.min((viewport.clientWidth - 32) / active.width, (viewport.clientHeight - 32) / active.height), 0.1, 8);
    active.x = (viewport.clientWidth - active.width * active.zoom) / 2;
    active.y = (viewport.clientHeight - active.height * active.zoom) / 2;
    applyTransform();
  }

  function resetDiagram() {
    if (!state.active) return;
    state.active.zoom = 1;
    state.active.x = 0;
    state.active.y = 0;
    applyTransform();
  }

  function zoomDiagram(factor, centerX, centerY) {
    var active = state.active;
    var viewport = state.dialog.querySelector(".mermaid-zoom-viewport");
    if (!active) return;
    var oldZoom = active.zoom;
    var newZoom = clamp(oldZoom * factor, 0.1, 8);
    var x = centerX == null ? viewport.clientWidth / 2 : centerX;
    var y = centerY == null ? viewport.clientHeight / 2 : centerY;
    active.x = x - (x - active.x) * (newZoom / oldZoom);
    active.y = y - (y - active.y) * (newZoom / oldZoom);
    active.zoom = newZoom;
    applyTransform();
  }

  function restoreSvg(active) {
    if (active.marker.parentNode) {
      active.marker.parentNode.insertBefore(active.svg, active.marker);
      active.marker.remove();
    } else {
      active.svg.remove();
    }
    if (active.className == null) active.svg.removeAttribute("class");
    else active.svg.setAttribute("class", active.className);
    if (active.widthAttr == null) active.svg.removeAttribute("width");
    else active.svg.setAttribute("width", active.widthAttr);
    if (active.heightAttr == null) active.svg.removeAttribute("height");
    else active.svg.setAttribute("height", active.heightAttr);
    if (active.transformAttr == null) active.svg.removeAttribute("transform");
    else active.svg.setAttribute("transform", active.transformAttr);
  }

  function closeViewer(returnFocus) {
    var active = state.active;
    if (!active) return;
    restoreSvg(active);
    state.active = null;
    if (state.dialog.open) state.dialog.close();
    if (returnFocus && active.trigger.isConnected) active.trigger.focus();
  }

  function openViewer(trigger, container, svg) {
    var dialog = createDialog();
    var viewport = dialog.querySelector(".mermaid-zoom-viewport");
    var marker = document.createComment("mermaid-zoom-svg");
    var size = svgSize(svg);
    state.active = {
      container: container,
      marker: marker,
      svg: svg,
      className: svg.getAttribute("class"),
      widthAttr: svg.getAttribute("width"),
      heightAttr: svg.getAttribute("height"),
      transformAttr: svg.getAttribute("transform"),
      trigger: trigger,
      width: size.width,
      height: size.height,
      zoom: 1,
      x: 0,
      y: 0,
      pointer: null,
    };
    svg.parentNode.insertBefore(marker, svg);
    viewport.appendChild(svg);
    svg.classList.add("mermaid-zoom-svg");
    svg.setAttribute("width", size.width);
    svg.setAttribute("height", size.height);
    applyTransform();
    dialog.showModal();
    dialog.querySelector('[data-mermaid-action="close"]').focus();
    requestAnimationFrame(fitDiagram);
  }

  function bindContainer(container) {
    if (!supportsModalDialog()) return;
    if (container.dataset.mermaidZoomBound === "true") return;
    var svg = container.querySelector("svg");
    if (!svg) return;
    var trigger = document.createElement("button");
    trigger.type = "button";
    trigger.className = "mermaid-zoom-trigger";
    trigger.textContent = "Expand diagram";
    trigger.setAttribute("aria-label", "Expand Mermaid diagram");
    trigger.addEventListener("click", function () { openViewer(trigger, container, svg); });
    container.appendChild(trigger);
    container.dataset.mermaidZoomBound = "true";
  }

  function scan() {
    if (state.active && !state.active.container.isConnected) closeViewer(false);
    document.querySelectorAll(".mermaid").forEach(bindContainer);
  }

  function init() {
    if (state.initialized) return;
    state.initialized = true;
    scan();
    if (document.body && typeof MutationObserver !== "undefined") {
      state.observer = new MutationObserver(scan);
      state.observer.observe(document.body, { childList: true, subtree: true });
    }
    if (typeof document$ !== "undefined" && document$ && typeof document$.subscribe === "function") {
      document$.subscribe(scan);
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
}());
