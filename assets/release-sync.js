// Copyright (C) 2026 Daniel Elliott / Barrer Software & Ash Forge.
// Live GitHub Releases auto-hydrator for ash-forge.com (zero dependencies, DOM textContent only).
(() => {
  'use strict';

  const CACHE_TTL_MS = 10 * 60 * 1000;
  const ALLOWED_PREFIX = 'https://github.com/';
  const ASSET_MATCHERS = {
    'setup-exe': (name) => /setup.*\.exe$/i.test(name),
    'portable-zip': (name) => /portable\.zip$/i.test(name),
    'apk': (name) => /\.apk$/i.test(name),
    'win-zip': (name) => /win-x64\.zip$/i.test(name),
    'linux-zip': (name) => /linux-x64\.zip$/i.test(name),
    'linux-tar': (name) => /linux-x64\.tar\.gz$/i.test(name),
    'linux-deb': (name) => /_amd64\.deb$/i.test(name),
    'linux-rpm': (name) => /\.x86_64\.rpm$/i.test(name),
    'macos-arm64-dmg': (name) => /macos-arm64\.dmg$/i.test(name),
    'macos-arm64-pkg': (name) => /macos-arm64\.pkg$/i.test(name),
    'macos-x64-dmg': (name) => /macos-x64\.dmg$/i.test(name),
    'macos-x64-pkg': (name) => /macos-x64\.pkg$/i.test(name),
    'sha256': (name) => /^SHA256SUMS\.txt$/i.test(name)
  };

  window.GLL_RELEASES = window.GLL_RELEASES || {};

  function fmtSize(bytes) {
    const n = Number(bytes);
    if (!Number.isFinite(n) || n <= 0) return '';
    if (n >= 1073741824) return (n / 1073741824).toFixed(2) + ' GB';
    if (n >= 1048576) return (n / 1048576).toFixed(1) + ' MB';
    if (n >= 1024) return (n / 1024).toFixed(1) + ' KB';
    return n + ' B';
  }

  function fmtDate(iso) {
    if (!iso) return '';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return '';
    return d.toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric', timeZone: 'UTC' });
  }

  function isSafeGitHubUrl(url, repo) {
    return typeof url === 'string' && url.startsWith(ALLOWED_PREFIX + repo + '/');
  }

  function readCache(repo) {
    try {
      const raw = sessionStorage.getItem('af_gh_rel_' + repo);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || !parsed.data) return null;
      return parsed;
    } catch {
      return null;
    }
  }

  function writeCache(repo, data) {
    try {
      sessionStorage.setItem('af_gh_rel_' + repo, JSON.stringify({ ts: Date.now(), data }));
    } catch { /* ignore storage quota/private mode */ }
  }

  async function fetchLatestRelease(repo) {
    const cached = readCache(repo);
    if (cached && (Date.now() - cached.ts) < CACHE_TTL_MS) {
      return cached.data;
    }
    try {
      const res = await fetch('https://api.github.com/repos/' + repo + '/releases/latest', {
        headers: { Accept: 'application/vnd.github+json' }
      });
      if (!res.ok) {
        return cached ? cached.data : null;
      }
      const rel = await res.json();
      if (!rel || !rel.tag_name) return cached ? cached.data : null;
      const summary = {
        tag: String(rel.tag_name),
        htmlUrl: String(rel.html_url || (ALLOWED_PREFIX + repo + '/releases/latest')),
        publishedAt: String(rel.published_at || ''),
        assets: Array.isArray(rel.assets) ? rel.assets.map((a) => ({
          name: String(a.name || ''),
          url: String(a.browser_download_url || ''),
          size: Number(a.size || 0)
        })) : []
      };
      writeCache(repo, summary);
      return summary;
    } catch {
      return cached ? cached.data : null;
    }
  }

  function pickAsset(rel, kind) {
    if (!rel || !kind || kind === 'release') return null;
    const fn = ASSET_MATCHERS[kind];
    if (!fn) return null;
    return rel.assets.find((a) => fn(a.name)) || null;
  }

  function applyTemplate(tpl, vars) {
    return tpl
      .replace(/\{ver\}/g, vars.ver || '')
      .replace(/\{file\}/g, vars.file || '')
      .replace(/\{size\}/g, vars.size || '')
      .replace(/\{date\}/g, vars.date || '');
  }

  function hydrateRepo(repo, rel) {
    if (!rel || !rel.tag) return;
    window.GLL_RELEASES[repo] = rel;
    const dateStr = fmtDate(rel.publishedAt);

    document.querySelectorAll('[data-gh-version="' + repo + '"]').forEach((el) => {
      const tpl = el.getAttribute('data-gh-template') || '{ver}';
      const assetKind = el.getAttribute('data-gh-asset') || '';
      const asset = pickAsset(rel, assetKind);
      el.textContent = applyTemplate(tpl, {
        ver: rel.tag,
        file: asset ? asset.name : '',
        size: asset ? fmtSize(asset.size) : '',
        date: dateStr
      });
    });

    document.querySelectorAll('[data-gh-link="' + repo + '"]').forEach((el) => {
      const kind = el.getAttribute('data-gh-asset') || 'release';
      const asset = pickAsset(rel, kind);
      const targetUrl = kind === 'release'
        ? rel.htmlUrl
        : (asset ? asset.url : rel.htmlUrl);
      if (isSafeGitHubUrl(targetUrl, repo)) {
        el.setAttribute('href', targetUrl);
      }
      const tpl = el.getAttribute('data-gh-template');
      if (tpl) {
        const sizeStr = asset ? fmtSize(asset.size) : '';
        el.textContent = applyTemplate(tpl, {
          ver: rel.tag,
          file: asset ? asset.name : '',
          size: sizeStr ? (' · ' + sizeStr) : '',
          date: dateStr
        });
      }
      if (asset && asset.name) {
        el.setAttribute('title', asset.name + (asset.size ? (' (' + fmtSize(asset.size) + ')') : ''));
      }
    });

    document.dispatchEvent(new CustomEvent('gll:release-loaded', { detail: { repo, release: rel } }));
  }

  function init() {
    const repos = new Set();
    document.querySelectorAll('[data-gh-version], [data-gh-link]').forEach((el) => {
      const r = el.getAttribute('data-gh-version') || el.getAttribute('data-gh-link');
      if (r && /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(r)) {
        repos.add(r);
      }
    });
    repos.forEach((repo) => {
      fetchLatestRelease(repo).then((rel) => {
        if (rel) hydrateRepo(repo, rel);
      });
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
