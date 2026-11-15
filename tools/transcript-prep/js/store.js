/*
 * Keeping work between visits. One project is kept in this browser's own storage
 * (IndexedDB), on this computer only:
 *
 *   OHDStore.load()        -> Promise<{ project, saved } | null>
 *   OHDStore.save(project) -> Promise<Date>     (when it was saved)
 *   OHDStore.clear()       -> Promise
 *   OHDStore.available()   -> Promise<boolean>
 *
 * A browser may refuse storage (a private window, a blocked setting, a full disk). Then
 * load() answers null, available() answers false and save() is rejected; the page says so
 * and "Save project" remains the way to keep work. The API key is never stored here.
 */
(function (root) {
  'use strict';

  var NAME = 'ohd-transcript-prep', STORE = 'project', KEY = 'current';
  var opening = null;

  function open() {
    if (opening) return opening;
    opening = new Promise(function (resolve, reject) {
      var request;
      try { request = root.indexedDB.open(NAME, 1); } catch (error) { reject(error); return; }
      request.onupgradeneeded = function () { request.result.createObjectStore(STORE); };
      request.onsuccess = function () { resolve(request.result); };
      request.onerror = function () { reject(request.error || new Error('Storage is not available.')); };
      request.onblocked = function () { reject(new Error('Storage is in use by another tab.')); };
    });
    opening.catch(function () { opening = null; });
    return opening;
  }

  function run(mode, work) {
    return open().then(function (db) {
      return new Promise(function (resolve, reject) {
        var result;
        var transaction = db.transaction(STORE, mode);
        transaction.oncomplete = function () { resolve(result); };
        transaction.onerror = transaction.onabort = function () { reject(transaction.error || new Error('Could not save.')); };
        var request = work(transaction.objectStore(STORE));
        if (request) request.onsuccess = function () { result = request.result; };
      });
    });
  }

  function load() {
    return run('readonly', function (store) { return store.get(KEY); }).then(function (record) {
      if (!record || !record.project) return null;
      return { project: record.project, saved: new Date(record.saved) };
    }).catch(function () { return null; });
  }

  function save(project) {
    var now = new Date();
    return run('readwrite', function (store) { store.put({ project: project, saved: now.getTime() }, KEY); }).then(function () { return now; });
  }

  function clear() {
    return run('readwrite', function (store) { store.delete(KEY); }).catch(function () { /* nothing to clear */ });
  }

  function available() {
    return open().then(function () { return true; }, function () { return false; });
  }

  root.OHDStore = { load: load, save: save, clear: clear, available: available };
})(window);
