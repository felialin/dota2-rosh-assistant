(function () {
  if (window.__roshBridgeInstalled) return;
  window.__roshBridgeInstalled = true;

  function post(payload) {
    try {
      if (window.ipc && typeof window.ipc.postMessage === "function") {
        window.ipc.postMessage(JSON.stringify(payload));
      }
    } catch (e) {
      // ignore IPC errors outside host
    }
  }

  let syncInProgress = false;
  let metaSentForBracket = null;
  let desiredBracket = "DIVINE";
  let lastDesiredKey = "";
  let lastRequestId = 0;

  // STRATZ currently exposes few stable data attributes. Keep its styled-component
  // selectors in one place and prefer semantic attributes whenever the page provides them.
  const DOM = {
    teams: '[data-team], [data-team-id], .sc-10beb4fb-0',
    columns: '[data-slot], [data-position], .sc-b6df28a4-0',
    heroRows: ".sc-474f537c-1",
    heroScore: '[data-score], span.sc-752b6164-0',
    slotHeader: '[data-slot-header], .sc-b6df28a4-1',
    pickedHero: 'img[data-hero-id], img.sc-9f181667-0',
    avatarTarget: '[data-hero-avatar], .sc-9f181667-2',
    modeButton: 'button[data-mode-toggle], button.hitagi__sc-t22b45-0',
    pickerButton: '.hitagi__sc-18l00mf-2',
  };

  function queryFirst(root, selector) {
    return root ? root.querySelector(selector) : null;
  }

  function queryAll(root, selector) {
    return root ? Array.from(root.querySelectorAll(selector)) : [];
  }

  function getTeamContainers() {
    const all = queryAll(document, DOM.teams);
    if (all.length === 2) return all;
    // Fallback heuristic if styled-components hash changes
    const radImg = document.querySelector('img[alt="天辉"], img[alt="Radiant"]');
    const direImg = document.querySelector('img[alt="夜魇"], img[alt="Dire"]');
    if (radImg && direImg) {
      const findTeamBox = (el) => {
        let cur = el.parentElement;
        while (cur && cur !== document.body) {
          if (getColumns(cur).length === 5) return cur;
          cur = cur.parentElement;
        }
        return null;
      };
      const r = findTeamBox(radImg);
      const d = findTeamBox(direImg);
      if (r && d) return [r, d];
    }
    return [];
  }

  function getColumns(teamEl) {
    if (!teamEl) return [];
    const cols = queryAll(teamEl, DOM.columns);
    if (cols.length === 5) return cols;
    const fallback = Array.from(teamEl.children).filter((el) => {
      const text = (el.textContent || "").trim();
      return el.querySelector("img") && text.length < 180;
    });
    return fallback.length === 5 ? fallback : [];
  }

  function heroRows(root = document) {
    const hashed = queryAll(root, DOM.heroRows);
    if (hashed.length > 0) return hashed;
    return Array.from(root.querySelectorAll("div")).filter((el) => {
      const img = el.querySelector(':scope > img, :scope img');
      const src = img ? img.getAttribute("src") || "" : "";
      return /\/heroes\/[^/]+_horz\./i.test(src) && el.children.length <= 6;
    });
  }

  function closestHeroRow(el) {
    let cur = el;
    while (cur && cur !== document.body) {
      if (heroRows(cur.parentElement || document).includes(cur)) return cur;
      cur = cur.parentElement;
    }
    return null;
  }

  function parseUrlBracket() {
    try {
      const sp = new URLSearchParams(window.location.search);
      return (sp.get("bracketIds") || "ALL").toUpperCase();
    } catch {
      return "UNKNOWN";
    }
  }

  function parseHeroRow(row) {
    const cls = Array.from(row.classList).find((c) => c.startsWith("heroId-"));
    let pos = 0;
    let isRadiant = false;
    let heroId = 0;
    if (cls) {
      // Format: heroId-<pos1to5>-<isRadiant1or0><heroId>
      const parts = cls.split("-");
      if (parts.length >= 3) {
        pos = parseInt(parts[1], 10) || 0;
        const tail = parts[2];
        if (tail.length >= 2) {
          isRadiant = tail[0] === "1";
          heroId = parseInt(tail.slice(1), 10) || 0;
        }
      }
    }
    const img = row.querySelector("img");
    const src = img ? img.getAttribute("src") || "" : "";
    const alt = img ? img.getAttribute("alt") || "" : "";
    const shortMatch = src.match(/\/heroes\/([^/?]+?)_horz\./i);
    const shortName = shortMatch ? shortMatch[1] : "";
    let qualified = true;
    if (img) {
      const inlineStyle = img.getAttribute("style") || "";
      if (inlineStyle.includes("grayscale")) {
        qualified = false;
      } else {
        const comp = window.getComputedStyle(img).filter || "";
        if (comp.includes("grayscale")) qualified = false;
      }
    }
    const scoreEl = queryFirst(row, DOM.heroScore) || queryAll(row, "span").find((el) =>
      /^[+-]?\d+(\.\d+)?$/.test((el.textContent || "").trim())
    );
    const scoreText = scoreEl ? (scoreEl.textContent || "").trim() : "";
    const score = parseFloat(scoreText);
    const banned = !!row.querySelector('[data-banned="true"]');
    return {
      heroId,
      pos,
      isRadiant,
      shortName,
      name: alt,
      imgUrl: src,
      score: Number.isFinite(score) ? score : null,
      scoreText,
      qualified,
      banned,
    };
  }

  function getCurrentBannedSet() {
    const banned = new Set();
    document.querySelectorAll('[data-banned="true"]').forEach((el) => {
      const row = closestHeroRow(el);
      if (!row) return;
      const info = parseHeroRow(row);
      if (info.heroId > 0) banned.add(info.heroId);
    });
    return banned;
  }

  function buildShortToIdMap() {
    const map = {};
    heroRows().forEach((row) => {
      const info = parseHeroRow(row);
      if (info.heroId > 0 && info.shortName) {
        map[info.shortName] = info.heroId;
      }
    });
    return map;
  }

  function detectPickedInCol(colEl, shortToId) {
    const header = queryFirst(colEl, DOM.slotHeader) || colEl;
    const pickedImg = queryFirst(header, DOM.pickedHero) || queryAll(header, "img").find((img) =>
      /\/heroes\/[^/]+_horz\./i.test(img.getAttribute("src") || "")
    );
    if (!pickedImg) return null;
    const wrap = pickedImg.closest("[data-banned]");
    if (wrap && wrap.getAttribute("data-banned") === "true") {
      return { banned: true, heroId: 0, name: pickedImg.getAttribute("alt") || "" };
    }
    const src = pickedImg.getAttribute("src") || "";
    const shortMatch = src.match(/\/heroes\/([^/?]+?)_horz\./i);
    const shortName = shortMatch ? shortMatch[1] : "";
    const heroId = shortToId[shortName] || 0;
    return {
      banned: false,
      heroId,
      shortName,
      name: pickedImg.getAttribute("alt") || "",
      imgUrl: src,
    };
  }

  function detectAuthState() {
    try {
      const hasProfile = !!document.querySelector('nav a[href^="/players/"]');
      const hasLoginBtn = Array.from(document.querySelectorAll("nav button, nav a")).some((el) =>
        /^(log\s*in|登录)$/i.test((el.textContent || "").trim())
      );
      const title = (document.title || "").toLowerCase();
      // Avoid calling document.body.innerText (which forces a full layout reflow across 1,280 hero rows!).
      // Only inspect body textContent when Rosh rows aren't loaded yet.
      let fetchError = false;
      let bodyNeedsVerify = false;
      const hasRows = heroRows().length >= 50;
      if (!hasRows) {
        const bodySample = ((document.body && document.body.textContent) || "").slice(0, 2000).toLowerCase();
        fetchError =
          bodySample.includes("failed to fetch") ||
          bodySample.includes("出了点问题");
        bodyNeedsVerify =
          bodySample.includes("verify you are human") ||
          bodySample.includes("checking your browser");
      }
      const needsVerify =
        fetchError ||
        bodyNeedsVerify ||
        title.includes("just a moment") ||
        title.includes("attention required");
      let loggedIn = null;
      if (hasProfile) loggedIn = true;
      else if (hasLoginBtn) loggedIn = false;
      return { loggedIn, needsVerify, fetchError };
    } catch {
      return { loggedIn: null, needsVerify: false, fetchError: false };
    }
  }

  function collectFullSnapshot(includeMeta) {
    const auth = detectAuthState();
    const teams = getTeamContainers();
    if (teams.length !== 2) {
      return {
        type: "stratz_state",
        ready: false,
        bracket: parseUrlBracket(),
        url: location.href,
        loggedIn: auth.loggedIn,
        needsVerify: auth.needsVerify,
      };
    }
    const shortToId = buildShortToIdMap();
    const radCols = getColumns(teams[0]);
    const direCols = getColumns(teams[1]);
    if (radCols.length !== 5 || direCols.length !== 5) {
      return {
        type: "stratz_state",
        ready: false,
        bracket: parseUrlBracket(),
        url: location.href,
        loggedIn: auth.loggedIn,
        needsVerify: auth.needsVerify,
      };
    }

    const totalRows = heroRows().length;
    if (totalRows < 50) {
      return {
        type: "stratz_state",
        ready: false,
        bracket: parseUrlBracket(),
        url: location.href,
        loggedIn: auth.loggedIn,
        needsVerify: auth.needsVerify,
      };
    }

    const readTeam = (cols, isRadiant) => {
      const picked = [null, null, null, null, null];
      const recs = [[], [], [], [], []];
      for (let i = 0; i < 5; i++) {
        const col = cols[i];
        const p = detectPickedInCol(col, shortToId);
        if (p && !p.banned && p.shortName) {
          picked[i] = p.heroId > 0 ? p.heroId : null;
        }
        const rows = heroRows(col);
        if (rows.length > 0) {
          // Keep top 40 non-banned heroes per column so HUD filter/search stays responsive
          for (let r = 0; r < rows.length && recs[i].length < 40; r++) {
            const info = parseHeroRow(rows[r]);
            if (info.heroId > 0 && !info.banned) {
              recs[i].push({
                heroId: info.heroId,
                shortName: info.shortName,
                name: info.name,
                imgUrl: info.imgUrl,
                score: info.score,
                scoreText: info.scoreText,
                qualified: info.qualified,
              });
            }
          }
        }
      }
      return { isRadiant, picked, recs };
    };

    const radiant = readTeam(radCols, true);
    const dire = readTeam(direCols, false);

    // Team header total scores (best effort)
    const getTeamScore = (teamEl) => {
      const header = teamEl.firstElementChild;
      if (!header) return null;
      const spans = Array.from(header.querySelectorAll("span"));
      for (let i = spans.length - 1; i >= 0; i--) {
        const t = (spans[i].textContent || "").trim();
        if (/^[+-]?\d+(\.\d+)?$/.test(t)) return parseFloat(t);
      }
      return null;
    };

    const payload = {
      type: "stratz_state",
      requestId: lastRequestId,
      ready: true,
      url: location.href,
      bracket: parseUrlBracket(),
      lang: document.documentElement.lang || "",
      loggedIn: auth.loggedIn,
      needsVerify: auth.needsVerify,
      radiantScore: getTeamScore(teams[0]),
      direScore: getTeamScore(teams[1]),
      bannedHeroIds: Array.from(getCurrentBannedSet()),
      radiant,
      dire,
    };

    if (includeMeta) {
      const qual = {};
      const names = [];
      const seenNames = new Set();
      // Only read qualification when team has unpicked columns (accurate baseline on initial load)
      const scanSide = (cols) => {
        for (let i = 0; i < 5; i++) {
          const rows = heroRows(cols[i]);
          if (rows.length < 80) continue;
          for (const row of rows) {
            const info = parseHeroRow(row);
            if (info.heroId <= 0) continue;
            if (!qual[info.heroId]) qual[info.heroId] = [false, false, false, false, false];
            if (info.qualified) qual[info.heroId][i] = true;
            if (!seenNames.has(info.heroId) && info.name) {
              seenNames.add(info.heroId);
              names.push([info.heroId, info.name, info.shortName]);
            }
          }
        }
      };
      scanSide(radCols);
      scanSide(direCols);
      payload.qualification = qual;
      payload.heroNames = names;
    }

    return payload;
  }

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  async function waitFor(predicate, timeout = 1600, interval = 40) {
    const deadline = Date.now() + timeout;
    while (Date.now() < deadline) {
      try {
        if (predicate()) return true;
      } catch {}
      await sleep(interval);
    }
    return false;
  }

  async function ensurePickMode(teamEl) {
    const btn = queryFirst(teamEl, DOM.modeButton);
    if (!btn) return;
    const text = (btn.textContent || "").trim();
    // When in ban mode, button says "选择选择" or "Select Picks"
    if (text.includes("Select Picks") || text === "选择选择") {
      btn.click();
      await waitFor(() => !((btn.textContent || "").trim().includes("Select Picks") || (btn.textContent || "").trim() === "选择选择"));
    }
  }

  async function ensureBanMode(teamEl) {
    const btn = queryFirst(teamEl, DOM.modeButton);
    if (!btn) return false;
    const text = (btn.textContent || "").trim();
    // When in pick mode, button says "选择禁用" or "Select Bans"
    if (text.includes("Select Bans") || text === "选择禁用") {
      btn.click();
      await waitFor(() => {
        const textAfter = (btn.textContent || "").trim();
        return textAfter.includes("Select Picks") || textAfter === "选择选择";
      });
      return true;
    }
    return text.includes("Select Picks") || text === "选择选择";
  }

  function findOpenBanColumn(teams, shortToId) {
    for (let t = 0; t < 2; t++) {
      const cols = getColumns(teams[t]);
      for (let i = 0; i < cols.length; i++) {
        const cur = detectPickedInCol(cols[i], shortToId);
        if (!cur || cur.banned) {
          return { teamEl: teams[t], isRadiant: t === 0, colIdx: i, colEl: cols[i] };
        }
      }
    }
    return null;
  }

  async function clearSlot(colEl) {
    const header = queryFirst(colEl, DOM.slotHeader) || colEl;
    if (!header) return false;
    const target = queryFirst(header, DOM.avatarTarget) || header;
    target.dispatchEvent(new PointerEvent("pointerover", { bubbles: true }));
    target.dispatchEvent(new PointerEvent("pointerenter", { bubbles: true }));
    target.dispatchEvent(new PointerEvent("pointermove", { bubbles: true }));
    target.dispatchEvent(new MouseEvent("mouseenter", { bubbles: true }));
    target.dispatchEvent(new MouseEvent("mouseover", { bubbles: true }));
    target.dispatchEvent(new MouseEvent("mousemove", { bubbles: true }));
    await sleep(60);
    const buttons = Array.from(header.querySelectorAll("button"));
    // Pick remove button while skipping the grid picker control.
    for (const btn of buttons) {
      if (!btn.closest(DOM.pickerButton)) {
        btn.click();
        await sleep(80);
        return true;
      }
    }
    return false;
  }

  async function pickHeroInSlot(colEl, pos1to5, isRadiant, heroId, shortName) {
    const className = `heroId-${pos1to5}-${isRadiant ? "1" : "0"}${heroId}`;
    let row = queryAll(colEl, `${DOM.heroRows}, [data-hero-row]`)
      .find((candidate) => candidate.classList.contains(className));
    if (!row && shortName) {
      const img = colEl.querySelector(`img[src*="/${shortName}_horz."]`);
      if (img) row = img.closest("[data-hero-row]") || img.closest(DOM.heroRows) || img.parentElement;
    }
    if (!row) {
      return false;
    }
    row.click();
    await sleep(85);
    return true;
  }

  function clickResetButton() {
    const btns = Array.from(document.querySelectorAll("button"));
    const resetBtn = btns.find((b) => {
      const t = (b.textContent || "").trim();
      return t === "重置" || t === "Reset";
    });
    if (resetBtn) {
      resetBtn.click();
      return true;
    }
    return false;
  }

  async function ensureBracket(bracket) {
    const target = (bracket || "DIVINE").toUpperCase();
    desiredBracket = target;
    const cur = parseUrlBracket();
    if (cur === target) return true;
    const url = new URL(window.location.href);
    url.searchParams.set("bracketIds", target);
    window.location.href = url.toString();
    return false;
  }

  async function syncDraft(desired) {
    if (syncInProgress) return;
    syncInProgress = true;
    try {
      lastRequestId = Number(desired.requestId || 0) || 0;
      if (desired.bracket) {
        const curB = parseUrlBracket();
        if (curB !== desired.bracket.toUpperCase()) {
          await ensureBracket(desired.bracket);
          return;
        }
      }

      const teams = getTeamContainers();
      if (teams.length !== 2) {
        post({ type: "stratz_status", ok: false, message: "STRATZ 页面尚未加载完成" });
        return;
      }

      await ensurePickMode(teams[0]);
      await ensurePickMode(teams[1]);

      const radCols = getColumns(teams[0]);
      const direCols = getColumns(teams[1]);
      if (radCols.length !== 5 || direCols.length !== 5) {
        post({ type: "stratz_status", ok: false, message: "STRATZ 阵容列结构发生变化" });
        return;
      }

      const shortToId = buildShortToIdMap();
      const shortMap = desired.shortNames || {};

      const desiredRad = desired.radiant || [null, null, null, null, null];
      const desiredDire = desired.dire || [null, null, null, null, null];
      const desiredBans = Array.from(
        new Set((desired.banned || []).map((x) => parseInt(x, 10)).filter((x) => x > 0))
      );
      const wantBanSet = new Set(desiredBans);
      const curBanSet = getCurrentBannedSet();

      // STRATZ R.O.S.H. has no single-hero unban button: if a previously banned hero was
      // removed (e.g. user unbanned it or it was actually picked), reload cleanly on DIVINE
      // and the next state push will re-apply exact bans + picks cleanly.
      let needUnban = false;
      for (const bid of curBanSet) {
        if (!wantBanSet.has(bid)) {
          needUnban = true;
          break;
        }
      }
      if (needUnban) {
        lastDesiredKey = "";
        window.location.href = `https://stratz.com/rosh/analysis?bracketIds=${encodeURIComponent(desiredBracket)}`;
        return;
      }

      // Step 0: Incrementally apply any newly detected banned heroes via STRATZ Ban mode
      const toBan = desiredBans.filter((id) => !curBanSet.has(id));
      if (toBan.length > 0) {
        const target = findOpenBanColumn(teams, shortToId);
        if (target && (await ensureBanMode(target.teamEl))) {
          const refreshedCols = getColumns(target.teamEl);
          const activeCol = refreshedCols[target.colIdx] || target.colEl;
          for (const hid of toBan) {
            const className = `heroId-${target.colIdx + 1}-${target.isRadiant ? "1" : "0"}${hid}`;
            let row = queryAll(activeCol, `${DOM.heroRows}, [data-hero-row]`)
              .find((candidate) => candidate.classList.contains(className));
            const sn = shortMap[String(hid)] || "";
            if (!row && sn) {
              const img = activeCol.querySelector(`img[src*="/${sn}_horz."]`);
              if (img) row = img.closest("[data-hero-row]") || img.closest(DOM.heroRows) || img.parentElement;
            }
            if (row && !row.querySelector('[data-banned="true"]')) {
              row.click();
              await sleep(55);
            }
          }
          await ensurePickMode(target.teamEl);
        }
      }

      // Step 1: Remove any slot whose current hero differs from desired
      let anyClearFailed = false;
      for (const [cols, wantArr] of [
        [radCols, desiredRad],
        [direCols, desiredDire],
      ]) {
        for (let i = 0; i < 5; i++) {
          const cur = detectPickedInCol(cols[i], shortToId);
          const want = wantArr[i] || null;
          if (cur && !cur.banned && cur.heroId !== want) {
            const ok = await clearSlot(cols[i]);
            if (!ok) anyClearFailed = true;
          }
        }
      }

      if (anyClearFailed) {
        // Fallback: click Reset then reload exact bracket cleanly
        clickResetButton();
        await sleep(120);
        const url = new URL(window.location.href);
        url.searchParams.set("bracketIds", desiredBracket);
        window.location.href = url.toString();
        return;
      }

      await sleep(60);
      const shortToIdAfterClear = buildShortToIdMap();

      // Step 2: Fill missing slots
      const syncSide = async (cols, wantArr, isRadiant) => {
        for (let i = 0; i < 5; i++) {
          const want = wantArr[i] || null;
          if (!want) continue;
          const cur = detectPickedInCol(cols[i], shortToIdAfterClear);
          if (cur && !cur.banned && cur.heroId === want) continue;
          await pickHeroInSlot(cols[i], i + 1, isRadiant, want, shortMap[String(want)] || "");
        }
      };

      await syncSide(radCols, desiredRad, true);
      await syncSide(direCols, desiredDire, false);

      await waitFor(() => {
        const now = collectFullSnapshot(false);
        return now.ready;
      }, 1800);
      const key = JSON.stringify({ b: desiredBracket, r: desiredRad, d: desiredDire, ban: desiredBans });
      lastDesiredKey = key;

      const curBracket = parseUrlBracket();
      const sendMeta = metaSentForBracket !== curBracket;
      const snap = collectFullSnapshot(sendMeta);
      if (snap.ready && sendMeta) metaSentForBracket = curBracket;
      post(snap);
    } catch (err) {
      post({ type: "stratz_status", ok: false, message: "同步 STRATZ 出错: " + String(err) });
    } finally {
      syncInProgress = false;
    }
  }

  async function resetDraftKeepBracket(bracket) {
    const target = (bracket || desiredBracket || "DIVINE").toUpperCase();
    desiredBracket = target;
    lastDesiredKey = "";
    // If any heroes are banned in DOM, reload cleanly on target bracket since STRATZ has no unban button.
    if (getCurrentBannedSet().size > 0) {
      window.location.href = `https://stratz.com/rosh/analysis?bracketIds=${encodeURIComponent(target)}`;
      return;
    }
    const teams = getTeamContainers();
    if (teams.length === 2) {
      const radCols = getColumns(teams[0]);
      const direCols = getColumns(teams[1]);
      let okAll = true;
      for (const cols of [radCols, direCols]) {
        for (let i = 0; i < 5; i++) {
          const header = queryFirst(cols[i], DOM.slotHeader) || cols[i];
          if (header && (queryFirst(header, DOM.pickedHero) || queryAll(header, "img").some((img) =>
            /\/heroes\/[^/]+_horz\./i.test(img.getAttribute("src") || "")
          ))) {
            const ok = await clearSlot(cols[i]);
            if (!ok) okAll = false;
          }
        }
      }
      if (okAll) {
        await sleep(150);
        const snap = collectFullSnapshot(false);
        post(snap);
        return;
      }
    }
    window.location.href = `https://stratz.com/rosh/analysis?bracketIds=${encodeURIComponent(target)}`;
  }

  function pollReadyAndReport(forceMeta) {
    const curBracket = parseUrlBracket();
    const shouldMeta = forceMeta || metaSentForBracket !== curBracket;
    const snap = collectFullSnapshot(shouldMeta);
    if (snap.ready && shouldMeta) {
      metaSentForBracket = curBracket;
    }
    post(snap);
  }

  window.__roshBridge = {
    syncDraft,
    resetDraftKeepBracket,
    pollReadyAndReport,
    ensureBracket,
    getLastDesiredKey: () => lastDesiredKey,
  };

  // Initial readiness watcher (stops sending meta once loaded, cheap polling)
  let bootTries = 0;
  let lastAuthSent = null;
  const bootTimer = setInterval(() => {
    bootTries++;
    const auth = detectAuthState();
    const authKey = `${auth.loggedIn}:${auth.needsVerify}:${auth.fetchError}`;
    if (authKey !== lastAuthSent && (auth.loggedIn !== null || auth.needsVerify)) {
      lastAuthSent = authKey;
      post({ type: "stratz_auth", loggedIn: auth.loggedIn, needsVerify: auth.needsVerify, fetchError: auth.fetchError, url: location.href });
    }
    const curBracket = parseUrlBracket();
    const snap = collectFullSnapshot(metaSentForBracket !== curBracket);
    if (snap.ready) {
      if (metaSentForBracket !== curBracket) metaSentForBracket = curBracket;
      post(snap);
      clearInterval(bootTimer);
    } else if (bootTries > 60) {
      post({ type: "stratz_status", ok: false, message: "等待 STRATZ 加载超时，可按 F9 打开窗口查看" });
      clearInterval(bootTimer);
    }
  }, 600);

  // Light auth watcher: stops polling completely once logged in & ready (zero idle overhead).
  const authTimer = setInterval(() => {
    if (metaSentForBracket && lastAuthSent === "true:false:false") {
      clearInterval(authTimer);
      return;
    }
    const auth = detectAuthState();
    const authKey = `${auth.loggedIn}:${auth.needsVerify}:${auth.fetchError}`;
    if (authKey !== lastAuthSent && (auth.loggedIn !== null || auth.needsVerify)) {
      lastAuthSent = authKey;
      post({ type: "stratz_auth", loggedIn: auth.loggedIn, needsVerify: auth.needsVerify, fetchError: auth.fetchError, url: location.href });
    }
  }, 2500);
})();
