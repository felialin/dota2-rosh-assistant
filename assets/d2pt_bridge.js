(function () {
  if (window.__d2ptBridgeInstalled) return;
  window.__d2ptBridgeInstalled = true;

  const VS_REQ_KEY = "__rosh_vs_req_v1";

  function post(payload) {
    try {
      if (window.ipc && typeof window.ipc.postMessage === "function") {
        window.ipc.postMessage(JSON.stringify(payload));
      }
    } catch (e) {}
  }

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  function slugFromSrc(src) {
    if (!src) return "";
    const m = String(src).match(/\/items\/([^/?#"']+?)\.(png|webp|jpg)/i);
    return m ? m[1].toLowerCase() : "";
  }

  function slugFromName(name) {
    if (!name) return "";
    return String(name)
      .toLowerCase()
      .replace(/['’]/g, "")
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "");
  }

  // D2PT card structure: <div class="min-w-0 rounded-xl ..."> -> <header> -> <div> -> <h3>
  function findCardByHeading(keyword) {
    const kw = keyword.toLowerCase();
    const headings = Array.from(document.querySelectorAll("h2, h3, h4"));
    for (const h of headings) {
      const txt = (h.textContent || "").trim().toLowerCase();
      if (txt && txt.includes(kw)) {
        const hdr = h.closest("header");
        if (hdr && hdr.parentElement) return hdr.parentElement;
        const sec = h.closest("section");
        if (sec) return sec;
        return h.parentElement?.parentElement?.parentElement || h.parentElement?.parentElement || null;
      }
    }
    return null;
  }

  function extractInventoryItems(inv) {
    const items = [];
    inv.querySelectorAll("button[data-icon]").forEach((btn) => {
      const img = btn.querySelector("img");
      const src = img ? img.getAttribute("src") || img.getAttribute("data-src") || "" : "";
      const aria = btn.getAttribute("aria-label") || "";
      const alt = img ? img.getAttribute("alt") || "" : "";
      const name = aria.split(".")[0].trim() || alt.trim() || "";
      const slug = slugFromSrc(src) || slugFromName(name);
      const id = parseInt(btn.getAttribute("data-item-id") || "0", 10) || 0;
      if (slug) {
        const iconUrl = src
          ? src.startsWith("http")
            ? src
            : `https://dota2protracker.com${src}`
          : `https://dota2protracker.com/static/items/${slug}.png`;
        items.push({ id, slug, name: name || slug, icon_url: iconUrl });
      }
    });
    return items;
  }

  function extractReport() {
    const url = location.href;
    if (!url.includes("dota2protracker.com/hero/") || url.includes("section=matches")) return null;

    // 1. Starting items (top 3 opening inventories)
    const starting = [];
    const startCard = findCardByHeading("starting items");
    if (startCard) {
      const invs = Array.from(startCard.querySelectorAll("[data-build-inventory]")).slice(0, 3);
      for (const inv of invs) {
        const row = inv.parentElement || inv;
        const txt = (row.textContent || "").replace(/\s+/g, " ").trim();
        const mm = txt.match(/(\d[\d,]*\s*matches)/i);
        const wm = txt.match(/([\d.]+%)\s*win/i);
        const lm = txt.match(/([+-]?[\d.]+%)\s*lane/i);
        const items = extractInventoryItems(inv);
        if (items.length > 0) {
          starting.push({
            matches: mm ? mm[1] : "",
            win_rate: wm ? wm[1] : "",
            lane_delta: lm ? lm[1] : "",
            items,
          });
        }
      }
    }

    // 2. Item progression (CORE + late sequence + average timing)
    const progression = [];
    const progCard = findCardByHeading("item progression");
    if (progCard) {
      progCard.querySelectorAll('div[role="group"]').forEach((grp) => {
        const iconEl = grp.querySelector("[data-icon]");
        if (!iconEl) return;
        const bg = iconEl.style.backgroundImage || iconEl.getAttribute("style") || "";
        const img = iconEl.querySelector("img");
        const imgSrc = img ? img.getAttribute("src") || "" : "";
        const aria = iconEl.getAttribute("aria-label") || "";
        const slug = slugFromSrc(bg) || slugFromSrc(imgSrc) || slugFromName(aria.split(".")[0]);
        if (!slug) return;
        const text = (grp.textContent || "").replace(/\s+/g, " ").trim();
        const tm = text.match(/(\d+m)/i);
        const timing = tm ? tm[1] : "";
        const isCore = /\bCORE\b/i.test(text);
        progression.push({
          slug,
          name: aria.split(".")[0].trim() || slug.replace(/_/g, " "),
          timing,
          is_core: isCore,
          icon_url: `https://dota2protracker.com/static/items/${slug}.png`,
        });
      });
    }

    // 3. Lategame 6-slot inventories (Minute 20-35, Minute 35-55, Minute 55+)
    const lategame = [];
    const lateCard = findCardByHeading("lategame");
    if (lateCard) {
      lateCard.querySelectorAll("[data-build-inventory]").forEach((inv) => {
        const block = inv.parentElement || inv;
        const rawTxt = (block.textContent || "").replace(/\s+/g, " ").trim();
        const lm = rawTxt.match(/Minute\s*[\d+\-–]+/i);
        const label = lm ? lm[0] : "后期出装";
        const items = extractInventoryItems(inv);
        if (items.length > 0) {
          lategame.push({ label, items });
        }
      });
    }

    // 4. Neutral items (Tier 1..4)
    const neutrals = [];
    const neutCard = findCardByHeading("neutral items");
    if (neutCard) {
      const tierLabels = Array.from(neutCard.querySelectorAll("span, div")).filter((el) =>
        /^Tier\s*[1-5]$/i.test((el.textContent || "").trim())
      );
      const seenTiers = new Set();
      for (const lbl of tierLabels) {
        const tierName = (lbl.textContent || "").trim();
        if (seenTiers.has(tierName)) continue;
        let box = lbl.parentElement;
        while (box && box !== neutCard && box.querySelectorAll("[data-neutral-item]").length === 0) {
          box = box.parentElement;
        }
        if (!box || box === neutCard) continue;
        seenTiers.add(tierName);
        const items = [];
        const seenSlug = new Set();
        box.querySelectorAll("[data-neutral-item]").forEach((el) => {
          const img = el.querySelector("img");
          const src = img ? img.getAttribute("src") || "" : "";
          const alt = img ? img.getAttribute("alt") || "" : "";
          const slug = slugFromSrc(src) || slugFromName(alt);
          if (!slug || seenSlug.has(slug)) return;
          seenSlug.add(slug);
          const wrap = el.parentElement || el;
          const wt = (wrap.textContent || "").replace(/\s+/g, " ").trim();
          const pcts = wt.match(/\d+(?:\.\d+)?%/g) || [];
          items.push({
            slug,
            name: alt || slug.replace(/_/g, " "),
            pick_rate: pcts[0] || "",
            win_rate: pcts[1] || "",
            icon_url: src
              ? src.startsWith("http")
                ? src
                : `https://dota2protracker.com${src}`
              : `https://dota2protracker.com/static/items/${slug}.png`,
          });
        });
        if (items.length > 0) {
          neutrals.push({ tier: tierName, items: items.slice(0, 4) });
        }
      }
    }

    // 5. Item Stats table (handle lazy-loaded below-fold rows where img.src === "")
    const stats = [];
    const statsCard = findCardByHeading("item stats") || document;
    statsCard.querySelectorAll(".datatable-row").forEach((row) => {
      const cells = Array.from(row.children);
      if (cells.length < 4) return;
      const img = cells[0].querySelector("img");
      const src = img ? img.getAttribute("src") || img.getAttribute("data-src") || "" : "";
      const alt = img ? img.getAttribute("alt") || "" : "";
      const spanTxt = (cells[0].querySelector("span")?.textContent || cells[0].textContent || "").trim();
      const name = spanTxt || alt;
      const slug = slugFromSrc(src) || slugFromName(alt || spanTxt);
      if (!slug) return;
      const buyTxt = (cells[1].textContent || "").replace(/\s+/g, " ").trim();
      const isCore = /\bCORE\b/i.test(buyTxt);
      const timeTxt = (cells[2].textContent || "").replace(/\s+/g, " ").trim();
      const tm = timeTxt.match(/(\d+m)/i);
      const rng = timeTxt.match(/(\([^)]+\))/);
      const lift = (cells[3].textContent || "").replace(/\s+/g, " ").trim();
      const iconUrl = src
        ? src.startsWith("http")
          ? src
          : `https://dota2protracker.com${src}`
        : `https://dota2protracker.com/static/items/${slug}.png`;
      stats.push({
        slug,
        name,
        buy_rate: buyTxt,
        avg_time: tm ? tm[1] : timeTxt,
        time_range: rng ? rng[1] : "",
        lift,
        is_core: isCore,
        icon_url: iconUrl,
      });
    });

    if (progression.length === 0 && stats.length === 0 && lategame.length === 0) return null;

    let summary = "";
    const bodyTxt = ((document.body && document.body.textContent) || "").slice(0, 2600);
    const sm = bodyTxt.match(/(\d[\d,]*\s*matches[^\n]{0,40})/i);
    if (sm) summary = sm[1].trim();

    const heroPart = (url.split("/hero/")[1] || "").split("?")[0];
    const roleMatch = url.match(/[?&]role=([^&]+)/i);
    const requestMatch = url.match(/[?&]rosh_request_id=(\d+)/i);
    return {
      hero_slug: decodeURIComponent(heroPart),
      role: roleMatch ? decodeURIComponent(roleMatch[1]) : "",
      request_id: requestMatch ? parseInt(requestMatch[1], 10) || 0 : 0,
      url,
      summary,
      starting,
      progression,
      lategame,
      neutrals,
      stats: stats.slice(0, 45),
    };
  }

  // ---- Instant client-side `vs <enemy>` Item Stats scanner on ?section=matches ----
  function setSvelteInputValue(inputEl, val) {
    const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value")?.set;
    if (setter) setter.call(inputEl, val);
    else inputEl.value = val;
    inputEl.dispatchEvent(new Event("input", { bubbles: true }));
    inputEl.dispatchEvent(new Event("change", { bubbles: true }));
  }

  function readMatchesItemStatsPanel(isFiltered) {
    // Locate "Item Stats" panel heading on ?section=matches
    const h3 = Array.from(document.querySelectorAll("h3")).find(
      (el) => (el.textContent || "").trim().toLowerCase() === "item stats"
    );
    if (!h3) return { items: [], matchCount: 0, winRate: null };

    // Walk up to the rounded-2xl panel wrapper that contains the item button grid
    let panel = h3.parentElement;
    while (panel && panel !== document.body && !panel.querySelector("div.flex.flex-wrap")) {
      panel = panel.parentElement;
    }

    // Parse filtered match count & winrate from "Filtered averages" banner
    let matchCount = 0;
    let winRate = null;
    const bodySample = ((document.body && document.body.textContent) || "").slice(0, 5000);
    const faMatch = bodySample.match(/Filtered\s+averages[\s\S]{0,120}?(\d[\d,]*)\s*matches/i);
    if (faMatch) {
      matchCount = parseInt(faMatch[1].replace(/,/g, ""), 10) || 0;
    } else if (!isFiltered) {
      const genericMatch = bodySample.match(/(\d[\d,]*)\s*matches/i);
      if (genericMatch) {
        matchCount = parseInt(genericMatch[1].replace(/,/g, ""), 10) || 0;
      }
    }
    const wrMatch = bodySample.match(/Filtered\s+averages[\s\S]{0,160}?([\d.]+)%\s*(?:WR|win)/i);
    if (wrMatch) {
      winRate = parseFloat(wrMatch[1]);
    }

    const items = [];
    const seen = new Map();
    if (panel) {
      const buttons = panel.querySelectorAll("div.flex.flex-wrap > button");
      buttons.forEach((btn) => {
        const divs = Array.from(btn.children).filter((el) => el.tagName === "DIV");
        if (divs.length < 3) return;
        const iconDiv = divs[0];
        const bg = iconDiv.style.backgroundImage || iconDiv.getAttribute("style") || "";
        const slug = slugFromSrc(bg);
        if (!slug) return;
        const qtySpan = iconDiv.querySelector("span");
        const qtyMatch = qtySpan ? (qtySpan.textContent || "").match(/x(\d+)/i) : null;
        const qty = qtyMatch ? parseInt(qtyMatch[1], 10) : 1;
        const timeMatch = (divs[1].textContent || "").match(/(\d+)\s*m/i);
        const avgMin = timeMatch ? parseInt(timeMatch[1], 10) : 0;
        const pctMatch = (divs[2].textContent || "").match(/([\d.]+)\s*%/);
        const buyPct = pctMatch ? parseFloat(pctMatch[1]) : 0;
        // If an item appears twice (e.g. x1 and x2 Null Talisman), keep the highest buy% entry
        const prev = seen.get(slug);
        if (!prev || buyPct > prev.buy_pct) {
          seen.set(slug, { slug, avg_min: avgMin, buy_pct: buyPct, qty });
        }
      });
    }
    seen.forEach((v) => items.push(v));
    return { items, matchCount, winRate };
  }

  let vsScanRunning = false;

  async function runPendingVsScan() {
    if (vsScanRunning) return;
    if (!location.href.includes("dota2protracker.com/hero/") || !location.href.includes("section=matches")) {
      return;
    }
    let req = null;
    try {
      const raw = sessionStorage.getItem(VS_REQ_KEY);
      if (!raw) return;
      req = JSON.parse(raw);
    } catch {
      return;
    }
    if (!req || !Array.isArray(req.enemies) || req.enemies.length === 0) return;

    // Wait until Match Filters input & Item Stats switch are mounted
    const inputEl =
      document.querySelector('.filter-help-zone input[type="text"]') ||
      document.querySelector('input[placeholder*="Hero, player"]');
    const statsSwitch = document.querySelector('button[role="switch"][aria-label="Item Stats"]');
    if (!inputEl || !statsSwitch) return;

    vsScanRunning = true;
    try {
      sessionStorage.removeItem(VS_REQ_KEY);

      // Ensure Item Stats panel is switched ON
      if (statsSwitch.getAttribute("aria-checked") !== "true") {
        statsSwitch.click();
        await sleep(220);
      }

      // Read Baseline (prefer wins baseline; fallback to all matches if few)
      const clearBtn = document.querySelector('button[aria-label="Clear match filter"]');
      if (clearBtn) {
        clearBtn.click();
        await sleep(140);
      } else if (inputEl.value) {
        setSvelteInputValue(inputEl, "");
        await sleep(160);
      }
      const baseline = readMatchesItemStatsPanel(false);

      const perEnemy = [];
      for (const enemy of req.enemies) {
        if (!enemy || !enemy.name) continue;
        // Prioritize WINNING matches (`vs <enemy>, win`) so we learn builds that WIN!
        setSvelteInputValue(inputEl, `vs ${enemy.name}, win`);
        await sleep(190);
        let res = readMatchesItemStatsPanel(true);
        let winsOnly = true;
        if (res.matchCount < 2) {
          // Fallback to all matches against this enemy if <2 wins exist in 126-match window
          setSvelteInputValue(inputEl, `vs ${enemy.name}`);
          await sleep(180);
          const allRes = readMatchesItemStatsPanel(true);
          if (allRes.matchCount > res.matchCount) {
            res = allRes;
            winsOnly = false;
          }
        }
        perEnemy.push({
          enemy_id: enemy.id,
          enemy_name: enemy.name,
          is_lane: !!enemy.is_lane,
          is_pair: false,
          wins_only: winsOnly,
          source: "d2pt",
          enemy_pos: enemy.pos || 0,
          matches: res.matchCount,
          win_rate: res.winRate,
          items: res.items,
        });
      }

      // Bonus: Probe top-2 enemy core pair (`vs <core1>, vs <core2>`) — 190ms client-side.
      // If >=3 overlapping high-MMR games exist, include with high pair weight!
      const coreEnemies = req.enemies
        .filter((e) => e && e.name && (e.is_lane || e.pos === 1 || e.pos === 2 || e.pos === 3))
        .sort((a, b) => (b.is_lane ? 1 : 0) - (a.is_lane ? 1 : 0) || (a.pos || 9) - (b.pos || 9));
      if (coreEnemies.length >= 2) {
        const c1 = coreEnemies[0];
        const c2 = coreEnemies[1];
        setSvelteInputValue(inputEl, `vs ${c1.name}, vs ${c2.name}`);
        await sleep(190);
        const pairRes = readMatchesItemStatsPanel(true);
        if (pairRes.matchCount >= 3 && pairRes.items.length > 0) {
          perEnemy.push({
            enemy_id: c1.id,
            enemy_name: `${c1.name}+${c2.name}`,
            is_lane: true,
            is_pair: true,
            wins_only: false,
            source: "d2pt_pair",
            enemy_pos: c1.pos || 2,
            matches: pairRes.matchCount,
            win_rate: pairRes.winRate,
            items: pairRes.items,
          });
        }
      }

      // Reset filter cleanly when done
      setSvelteInputValue(inputEl, "");
      await sleep(80);

      post({
        type: "d2pt_vs_stats",
        ok: true,
        request_id: req.request_id || 0,
        hero_id: req.hero_id || 0,
        position: req.position || 2,
        baseline_matches: baseline.matchCount,
        baseline_items: baseline.items,
        per_enemy: perEnemy,
      });
    } catch (err) {
      post({
        type: "d2pt_vs_stats",
        ok: false,
        request_id: req.request_id || 0,
        hero_id: req.hero_id || 0,
        position: req.position || 2,
        message: String(err),
      });
    } finally {
      vsScanRunning = false;
    }
  }

  function startVsScan(req) {
    try {
      sessionStorage.setItem(VS_REQ_KEY, JSON.stringify(req));
      if (location.href.includes("section=matches")) {
        runPendingVsScan();
        return;
      }
      const targetUrl = new URL(location.href);
      targetUrl.searchParams.set("section", "matches");
      // Try clicking the Matches tab for instant SPA switch; fallback to navigation
      const matchLink =
        document.querySelector('button[data-section-key="matches"]') ||
        Array.from(document.querySelectorAll("a, button")).find((el) => {
          const href = el.getAttribute("href") || "";
          const txt = (el.textContent || "").trim().toLowerCase();
          return href.includes("section=matches") || txt === "matches";
        });
      if (matchLink) {
        matchLink.click();
        setTimeout(() => {
          if (!location.href.includes("section=matches")) {
            window.location.href = targetUrl.toString();
          }
        }, 450);
      } else {
        window.location.href = targetUrl.toString();
      }
    } catch {}
  }

  // ---- STRATZ Divine+ Winning Guides Extractor (`stratz.com/heroes/<id>/guides?...`) ----
  function extractStratzGuides() {
    const url = location.href;
    if (!url.includes("stratz.com/heroes/") || !url.includes("/guides")) return null;
    const sp = new URLSearchParams(location.search);
    const requestId = parseInt(sp.get("rosh_request_id") || "0", 10) || 0;
    const againstId = parseInt(sp.get("againstHeroId") || "0", 10) || 0;
    const posStr = sp.get("positionId") || "";
    const posMatch = posStr.match(/POSITION_(\d)/i);
    const position = posMatch ? parseInt(posMatch[1], 10) : 0;
    const heroMatch = url.match(/\/heroes\/(\d+)/i);
    const heroId = heroMatch ? parseInt(heroMatch[1], 10) : 0;
    if (!heroId || !againstId) return null;

    const cards = Array.from(document.querySelectorAll('a[href*="/guides/view-hero"]'));
    // Check if STRATZ explicitly rendered empty state ("0 Guides" / "End" disabled)
    const bodyTxt = ((document.body && document.body.textContent) || "").slice(0, 2400);
    const hasGuideUi =
      cards.length > 0 ||
      /0\s*Guides/i.test(bodyTxt) ||
      /0\s*指南/i.test(bodyTxt) ||
      /Against/i.test(bodyTxt);
    if (!hasGuideUi) return null;

    const itemAcc = new Map();
    let validCards = 0;
    for (const card of cards.slice(0, 30)) {
      const seenInCard = new Set();
      let foundAny = false;
      card.querySelectorAll('div > img[src*="/items/"]').forEach((img) => {
        const src = img.getAttribute("src") || "";
        const slug = slugFromSrc(src);
        if (!slug || seenInCard.has(slug)) return;
        const sib = img.nextElementSibling;
        const ts = sib ? (sib.textContent || "").trim() : "";
        const tm = ts.match(/^(\d{1,2}):(\d{2})$/);
        if (!tm) return; // Skip untimed Aegis / neutral slot
        const mins = parseInt(tm[1], 10) + (parseInt(tm[2], 10) >= 30 ? 1 : 0);
        seenInCard.add(slug);
        foundAny = true;
        const prev = itemAcc.get(slug) || { count: 0, minSum: 0 };
        prev.count += 1;
        prev.minSum += mins;
        itemAcc.set(slug, prev);
      });
      if (foundAny) validCards++;
    }

    const items = [];
    if (validCards > 0) {
      itemAcc.forEach((v, slug) => {
        items.push({
          slug,
          avg_min: Math.round(v.minSum / v.count),
          buy_pct: Math.round((v.count * 1000) / validCards) / 10,
          qty: 1,
        });
      });
    }
    return {
      type: "stratz_guide_stats",
      ok: true,
      request_id: requestId,
      hero_id: heroId,
      position,
      enemy_id: againstId,
      matches: validCards,
      items,
    };
  }

  window.__d2ptBridge = { startVsScan };

  let lastUrl = location.href;
  let tries = 0;
  let sentForUrl = "";

  function pollOnce() {
    if (location.href !== lastUrl) {
      lastUrl = location.href;
      tries = 0;
      sentForUrl = "";
    }

    // Handle STRATZ Divine+ Winning Guides background enrichment
    if (location.href.includes("stratz.com/heroes/") && location.href.includes("/guides")) {
      if (sentForUrl === location.href) return;
      tries++;
      const g = extractStratzGuides();
      if (g && (g.matches > 0 || tries >= 8)) {
        sentForUrl = location.href;
        post(g);
      } else if (tries >= 20) {
        sentForUrl = location.href;
        const sp = new URLSearchParams(location.search);
        const heroMatch = location.href.match(/\/heroes\/(\d+)/i);
        post({
          type: "stratz_guide_stats",
          ok: false,
          request_id: parseInt(sp.get("rosh_request_id") || "0", 10) || 0,
          hero_id: heroMatch ? parseInt(heroMatch[1], 10) : 0,
          enemy_id: parseInt(sp.get("againstHeroId") || "0", 10) || 0,
          matches: 0,
          items: [],
        });
      }
      return;
    }

    if (!location.href.includes("dota2protracker.com/hero/")) return;

    // On ?section=matches, execute any queued per-enemy Item Stats scan
    if (location.href.includes("section=matches")) {
      runPendingVsScan();
      return;
    }

    if (sentForUrl === location.href) return;
    tries++;
    const report = extractReport();
    const isRich =
      report &&
      report.progression.length > 0 &&
      (report.lategame.length > 0 || report.stats.length >= 6 || tries >= 8);
    if (isRich || (report && tries >= 12)) {
      sentForUrl = location.href;
      post({ type: "d2pt_report", ok: true, request_id: report.request_id || 0, report });
    } else if (tries >= 36) {
      sentForUrl = location.href;
      post({
        type: "d2pt_report",
        ok: false,
        url: location.href,
        request_id: report && report.request_id ? report.request_id : 0,
        message: "D2PT 页面加载超时或结构变化，可参考下方 OpenDota 真实对局。",
      });
    }
  }

  setInterval(pollOnce, 450);
})();
