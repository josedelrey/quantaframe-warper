'use strict'
const { contextBridge, ipcRenderer } = require('electron')
contextBridge.exposeInMainWorld('desktop', {
  choose: kind => ipcRenderer.invoke('choose', kind),
  readProject: path => ipcRenderer.invoke('read-project', path),
  saveProject: (path, data) => ipcRenderer.invoke('save-project', path, data),
  listFolder: path => ipcRenderer.invoke('list-folder', path),
  readFolders: () => ipcRenderer.invoke('read-folders'),
  saveFolders: folders => ipcRenderer.invoke('save-folders', folders)
})
