// Loading, refresh scheduling, and the full-screen loader for the dashboard.
(function (root) {
  'use strict';

  const DEFAULTS = Object.freeze({
    refreshMs: 2000,
    timeoutMs: 15000,
    maxBackoffMs: 15000
  });

  class LoadError extends Error {
    constructor(kind, message) {
      super(message);
      this.name = 'LoadError';
      this.kind = kind;
    }
  }

  function describeFailure(error, timedOut, timeoutMs) {
    if (error instanceof LoadError) return error;
    if (timedOut) {
      return new LoadError('timeout', `The server did not answer within ${Math.round(timeoutMs / 1000)} seconds.`);
    }
    if (error instanceof SyntaxError) {
      return new LoadError('invalid', 'The server sent data this page could not read.');
    }
    return new LoadError('network', 'Could not reach the dashboard server.');
  }

  function describeStatus(status) {
    if (status === 502 || status === 503 || status === 504) {
      return new LoadError('unavailable', 'The inference service is not responding.');
    }
    return new LoadError('server', `The server returned an error (HTTP ${status}).`);
  }

  /** Fetches one snapshot; resolves {unchanged: true} when `etag` still matches. */
  function createSnapshotClient({endpoint, fetchImpl, timeoutMs = DEFAULTS.timeoutMs}) {
    async function request(url, etag, signal) {
      const response = await fetchImpl(url, {
        cache: 'no-store',
        signal,
        headers: etag ? {'If-None-Match': etag} : {}
      });
      if (response.status === 304) return {unchanged: true, etag};
      if (!response.ok) throw describeStatus(response.status);
      return {unchanged: false, etag: response.headers.get('ETag'), snapshot: await response.json()};
    }

    return async function fetchSnapshot(query, {etag = null, signal} = {}) {
      const controller = new AbortController();
      let timedOut = false;
      const cancel = () => controller.abort();
      signal?.addEventListener('abort', cancel);
      const deadline = setTimeout(() => { timedOut = true; controller.abort(); }, timeoutMs);
      try {
        return await request(`${endpoint}?${query}`, etag, controller.signal);
      } catch (error) {
        throw describeFailure(error, timedOut, timeoutMs);
      } finally {
        clearTimeout(deadline);
        signal?.removeEventListener('abort', cancel);
      }
    };
  }

  function retryDelay(failures, {refreshMs, maxBackoffMs}) {
    return Math.min(maxBackoffMs, refreshMs * 2 ** Math.max(0, failures - 1));
  }

  /**
   * Runs one load at a time. A newer load cancels the older one, and only the
   * newest result reaches the listeners.
   */
  class SnapshotPoller {
    constructor({fetchSnapshot, listeners, isHidden = () => false, ...timing}) {
      this.fetchSnapshot = fetchSnapshot;
      this.listeners = listeners;
      this.isHidden = isHidden;
      this.timing = {...DEFAULTS, ...timing};
      this.query = null;
      this.etag = null;
      this.loadedQuery = null;
      this.failures = 0;
      this.paused = false;
      this.active = null;
      this.timer = null;
    }

    get hasData() { return this.loadedQuery !== null; }

    load(query, mode = 'foreground') {
      this.cancel();
      this.query = query;
      return this.run(mode);
    }

    async run(mode) {
      const controller = new AbortController();
      this.active = controller;
      const query = this.query;
      this.listeners.onStart(mode);
      try {
        const etag = query === this.loadedQuery ? this.etag : null;
        const result = await this.fetchSnapshot(query, {etag, signal: controller.signal});
        if (this.active !== controller) return;
        this.accept(query, result, mode);
      } catch (error) {
        if (this.active !== controller) return;
        this.reject(error, mode);
      } finally {
        if (this.active === controller) {
          this.active = null;
          this.schedule();
        }
      }
    }

    accept(query, result, mode) {
      try {
        this.listeners.onSuccess(result, mode);
      } catch (error) {
        console.error('Could not draw dashboard data', error);
        this.etag = null;
        throw new LoadError('render', 'This page could not display the data it received.');
      }
      this.failures = 0;
      this.loadedQuery = query;
      this.etag = result.etag;
    }

    reject(error, mode) {
      this.failures += 1;
      // After a failed page change, keep refreshing what is on screen.
      if (this.hasData && mode === 'foreground') this.query = this.loadedQuery;
      this.listeners.onFailure(error, mode);
    }

    schedule() {
      clearTimeout(this.timer);
      if (this.paused || this.active || this.query === null) return;
      this.timer = setTimeout(() => this.refresh(), retryDelay(this.failures, this.timing));
    }

    refresh() {
      if (this.paused || this.active || this.query === null) return;
      if (this.isHidden()) return;
      this.run('background');
    }

    /** Changes what the next refresh asks for without loading now. */
    retarget(query) {
      this.cancel();
      this.query = query;
      this.schedule();
    }

    cancel() {
      clearTimeout(this.timer);
      const active = this.active;
      this.active = null;
      active?.abort();
    }

    pause() {
      this.paused = true;
      this.cancel();
    }

    resume() {
      this.paused = false;
      return this.run(this.hasData ? 'background' : 'foreground');
    }
  }

  /** Drives the full-screen overlay that covers the page during a load. */
  class PageLoader {
    constructor(overlay, content, {slowAfterMs = 4000} = {}) {
      this.overlay = overlay;
      this.content = content;
      this.title = overlay.querySelector('[data-loader="title"]');
      this.detail = overlay.querySelector('[data-loader="detail"]');
      this.retry = overlay.querySelector('[data-loader="retry"]');
      this.slowAfterMs = slowAfterMs;
      this.slowTimer = null;
    }

    get state() { return this.overlay.dataset.state; }

    onRetry(handler) { this.retry.addEventListener('click', handler); }

    showLoading(title, {overContent = false} = {}) {
      this.show('loading', title, '');
      this.overlay.toggleAttribute('data-over-content', overContent);
      this.slowTimer = setTimeout(() => {
        this.detail.textContent = 'This is taking longer than usual…';
      }, this.slowAfterMs);
    }

    showError(title, detail) {
      const entering = this.state !== 'error';
      this.show('error', title, detail);
      this.overlay.removeAttribute('data-over-content');
      if (entering) this.retry.focus({preventScroll: true});
    }

    markRetrying(detail) {
      this.detail.textContent = detail;
    }

    hide() {
      clearTimeout(this.slowTimer);
      this.overlay.dataset.state = 'idle';
      this.overlay.hidden = true;
      this.content.inert = false;
      this.content.removeAttribute('aria-busy');
    }

    show(state, title, detail) {
      clearTimeout(this.slowTimer);
      this.overlay.dataset.state = state;
      this.overlay.hidden = false;
      this.title.textContent = title;
      this.detail.textContent = detail;
      this.retry.hidden = state !== 'error';
      this.content.inert = true;
      this.content.setAttribute('aria-busy', String(state === 'loading'));
    }
  }

  const api = {LoadError, createSnapshotClient, retryDelay, SnapshotPoller, PageLoader};
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.DashboardLoading = api;
})(globalThis);
