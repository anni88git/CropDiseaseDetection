/* ══════════════════════════════════════════════════════════════
   KSETRIN MOTION & UI ENGINE — React Bits-Inspired Vanilla Runtime
   ══════════════════════════════════════════════════════════════ */

(function (global) {
  'use strict';

  const THEME_KEY = 'ksetrin_theme';

  /* ── 1. Theme Manager (Claude Light / OpenAI Studio Dark) ── */
  function getInitialTheme() {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
    return 'light';
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(THEME_KEY, theme);
    document.querySelectorAll('[data-theme-icon]').forEach(el => {
      el.innerHTML = theme === 'dark'
        ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="16" height="16"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>'
        : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="16" height="16"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>';
    });
    document.querySelectorAll('[data-theme-label]').forEach(el => {
      el.textContent = theme === 'dark' ? 'Light Mode' : 'Dark Mode';
    });
  }

  function toggleTheme(event) {
    const current = document.documentElement.getAttribute('data-theme') || 'light';
    const next = current === 'dark' ? 'light' : 'dark';
    applyTheme(next);
    if (event && event.clientX) {
      triggerClickSpark(event.clientX, event.clientY);
    }
    return next;
  }

  /* ── 2. Spotlight Card Cursor Tracking ── */
  function initSpotlightCards() {
    document.addEventListener('pointermove', (e) => {
      const card = e.target.closest('.spotlight-card');
      if (!card) return;
      const rect = card.getBoundingClientRect();
      card.style.setProperty('--sx', `${e.clientX - rect.left}px`);
      card.style.setProperty('--sy', `${e.clientY - rect.top}px`);
    }, { passive: true });
  }

  /* ── 3. BlurText Word-by-Word Reveal ── */
  function animateBlurText(el, staggerMs = 42) {
    if (!el) return;
    const raw = (el.getAttribute('data-raw-text') || el.textContent || '').trim();
    el.setAttribute('data-raw-text', raw);
    const words = raw.split(/\s+/).filter(Boolean);
    el.innerHTML = words.map((word, idx) => {
      const safe = escapeHtml(word);
      return `<span class="blur-word" style="--delay:${idx * staggerMs}ms">${safe}</span>`;
    }).join(' ');
  }

  /* ── 4. Smooth CountUp Number Animation ── */
  function animateCountUp(el, target, options = {}) {
    if (!el) return;
    const {
      duration = 850,
      decimals = 0,
      suffix = '',
      prefix = ''
    } = options;
    const startVal = 0;
    const endVal = Number(target) || 0;
    const startTime = performance.now();

    function frame(now) {
      const elapsed = now - startTime;
      const progress = Math.min(elapsed / duration, 1);
      // Ease-out quintic for snappy deceleration
      const eased = 1 - Math.pow(1 - progress, 4);
      const current = startVal + (endVal - startVal) * eased;
      el.textContent = `${prefix}${current.toFixed(decimals)}${suffix}`;
      if (progress < 1) {
        requestAnimationFrame(frame);
      } else {
        el.textContent = `${prefix}${endVal.toFixed(decimals)}${suffix}`;
      }
    }
    requestAnimationFrame(frame);
  }

  /* ── 5. Sliding Pill / Magic Tab Indicator ── */
  function positionPill(container, activeBtn, indicator) {
    if (!container || !activeBtn || !indicator) return;
    const cRect = container.getBoundingClientRect();
    const bRect = activeBtn.getBoundingClientRect();
    if (bRect.width === 0 || bRect.height === 0) return;

    const x = bRect.left - cRect.left;
    const y = bRect.top - cRect.top;
    indicator.style.width = `${bRect.width}px`;
    indicator.style.height = `${bRect.height}px`;
    indicator.style.transform = `translate3d(${x}px, ${y}px, 0)`;
    indicator.style.opacity = '1';
  }

  /* ── 6. React Bits ClickSpark Burst ── */
  function triggerClickSpark(x, y, color) {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const theme = document.documentElement.getAttribute('data-theme');
    const sparkColor = color || (theme === 'dark' ? '#34D399' : '#1B5E3F');
    const count = 8;

    for (let i = 0; i < count; i++) {
      const spark = document.createElement('span');
      spark.className = 'click-spark';
      spark.style.left = `${x}px`;
      spark.style.top = `${y}px`;
      spark.style.background = sparkColor;
      document.body.appendChild(spark);

      const angle = (Math.PI * 2 * i) / count + (Math.random() * 0.25 - 0.125);
      const dist = 20 + Math.random() * 18;
      const dx = Math.cos(angle) * dist;
      const dy = Math.sin(angle) * dist;

      const anim = spark.animate([
        { transform: 'translate(-50%, -50%) scale(1)', opacity: 0.95 },
        { transform: `translate(calc(-50% + ${dx}px), calc(-50% + ${dy}px)) scale(0.15)`, opacity: 0 }
      ], {
        duration: 420,
        easing: 'cubic-bezier(0.22, 1, 0.36, 1)'
      });

      anim.onfinish = () => spark.remove();
    }
  }

  /* ── 7. Non-blocking Toast Notifications ── */
  function ensureToastContainer() {
    let c = document.getElementById('ksetrin-toast-container');
    if (!c) {
      c = document.createElement('div');
      c.id = 'ksetrin-toast-container';
      c.className = 'toast-container';
      document.body.appendChild(c);
    }
    return c;
  }

  function showToast(message, type = 'success', duration = 3000) {
    const container = ensureToastContainer();
    const toast = document.createElement('div');
    toast.className = `k-toast ${type}`;
    toast.innerHTML = `<span class="k-toast-dot"></span><span>${escapeHtml(message)}</span>`;
    container.appendChild(toast);

    requestAnimationFrame(() => toast.classList.add('show'));

    setTimeout(() => {
      toast.classList.remove('show');
      setTimeout(() => toast.remove(), 300);
    }, duration);
  }

  /* ── 8. XSS-Safe Markdown Renderer (for Claude-like AI Chat) ── */
  function escapeHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatInlineMarkdown(escapedLine) {
    return escapedLine
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
  }

  function renderMarkdownSafe(rawText) {
    const escaped = escapeHtml(rawText || '');
    const lines = escaped.split(/\r?\n/);
    const htmlParts = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) { htmlParts.push('</ul>'); inUl = false; }
      if (inOl) { htmlParts.push('</ol>'); inOl = false; }
    };

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line) {
        closeLists();
        continue;
      }

      // Heading
      const headingMatch = line.match(/^#{1,4}\s+(.+)$/);
      if (headingMatch) {
        closeLists();
        htmlParts.push(`<h4>${formatInlineMarkdown(headingMatch[1])}</h4>`);
        continue;
      }

      // Bullet list
      const ulMatch = line.match(/^[-*•]\s+(.+)$/);
      if (ulMatch) {
        if (inOl) { htmlParts.push('</ol>'); inOl = false; }
        if (!inUl) { htmlParts.push('<ul>'); inUl = true; }
        htmlParts.push(`<li>${formatInlineMarkdown(ulMatch[1])}</li>`);
        continue;
      }

      // Numbered list
      const olMatch = line.match(/^\d+[.)]\s+(.+)$/);
      if (olMatch) {
        if (inUl) { htmlParts.push('</ul>'); inUl = false; }
        if (!inOl) { htmlParts.push('<ol>'); inOl = true; }
        htmlParts.push(`<li>${formatInlineMarkdown(olMatch[1])}</li>`);
        continue;
      }

      closeLists();
      htmlParts.push(`<p>${formatInlineMarkdown(line)}</p>`);
    }

    closeLists();
    return htmlParts.join('');
  }

  /* ── Initialize on Load ── */
  applyTheme(getInitialTheme());
  document.addEventListener('DOMContentLoaded', () => {
    applyTheme(getInitialTheme());
    initSpotlightCards();
    document.querySelectorAll('[data-blur-text]').forEach(el => animateBlurText(el));
  });

  global.KsetrinUI = {
    applyTheme,
    toggleTheme,
    animateBlurText,
    animateCountUp,
    positionPill,
    triggerClickSpark,
    showToast,
    escapeHtml,
    renderMarkdownSafe
  };
})(window);
