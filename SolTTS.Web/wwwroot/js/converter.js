// ============================================================
// SolTTS WebUI — Converter Module
// Model converter and file picker
// ============================================================

const Converter = {
    fpCallback: null,
    fpPattern: null,
    fpCurrentDir: null,
    fpSelectedFile: null,

    init() {
        this.checkEnv();
        document.getElementById('conv-ckpt-browse').addEventListener('click', () => {
            this.openFilePicker('*.ckpt', (path) => document.getElementById('conv-ckpt').value = path);
        });
        document.getElementById('conv-pth-browse').addEventListener('click', () => {
            this.openFilePicker('*.pth', (path) => document.getElementById('conv-pth').value = path);
        });
        document.getElementById('conv-start-btn').addEventListener('click', () => this.start());

        document.getElementById('fp-confirm').addEventListener('click', () => {
            if (this.fpSelectedFile && this.fpCallback) this.fpCallback(this.fpSelectedFile);
            document.getElementById('file-picker-modal').style.display = 'none';
        });
        document.getElementById('file-picker-close').addEventListener('click', () => {
            document.getElementById('file-picker-modal').style.display = 'none';
        });
        document.getElementById('fp-up').addEventListener('click', () => {
             if (this.fpCurrentDir) {
                 const parent = this.fpCurrentDir.split('/').slice(0, -1).join('/');
                 this.browseDir(parent);
             }
        });
    },

    async checkEnv() {
        const el = document.getElementById('converter-env-status');
        if (!el) return;
        try {
            const r = await fetch('/api/tts/converter/status');
            const data = await r.json();
            App.clear(el);
            if (data.available) {
                el.appendChild(App.el('span', { style: { color: '#22c55e' }, text: t('✓ Python environment ready') }));
            } else {
                el.appendChild(App.el('span', { style: { color: '#ef4444' }, text: t('⚠ Conversion environment incomplete') }));
                el.appendChild(App.el('br'));
                el.appendChild(App.el('span', { text: `Python: ${data.pythonAvailable ? '✓' : '✗'} · Script: ${data.scriptPresent ? '✓' : '✗'} · Templates: ${data.templatesPresent ? '✓' : '✗'}` }));
            }
        } catch (e) {
            App.clear(el);
            el.appendChild(App.el('span', { style: { color: '#f59e0b' }, text: t('⚠ Environment check request failed: {message}', { message: e.message }) }));
        }
    },

    openFilePicker(pattern, callback) {
        this.fpCallback = callback;
        this.fpPattern = pattern;
        this.fpSelectedFile = null;
        document.getElementById('fp-selected').textContent = '';
        document.getElementById('fp-confirm').disabled = true;
        document.getElementById('file-picker-modal').style.display = 'flex';
        document.getElementById('file-picker-title').textContent = t('Select {pattern} File', { pattern });
        this.browseDir(null);
    },

    async browseDir(path) {
        const list = document.getElementById('fp-list');
        App.clear(list);
        list.appendChild(App.el('div', { class: 'loading', text: t('Loading...') }));

        try {
            const queryObj = {};
            if (path) queryObj.path = path;
            if (this.fpPattern) queryObj.pattern = this.fpPattern;
            const query = new URLSearchParams(queryObj).toString();

            const r = await fetch(`/api/tts/fs/browse${query ? '?' + query : ''}`);
            const data = await r.json();

            this.fpCurrentDir = data.current || '';
            document.getElementById('fp-current-path').textContent = data.current || '/';

            App.clear(list);
            (data.entries || []).forEach(e => {
                const item = document.createElement('div');
                item.className = 'fp-item ' + (e.isDir ? 'dir' : 'file');

                const current = data.current || '';
                const fullPath = current ? `${current.replace(/[\/]$/, '')}/${e.name}` : e.name;

                item.appendChild(App.el('span', { class: 'icon', text: e.isDir ? '📁' : '📄' }));
                item.appendChild(App.el('span', { class: 'name', text: e.name }));
                item.appendChild(App.el('span', { class: 'size', text: e.isDir ? '' : (e.size / 1024 / 1024).toFixed(1) + ' MB' }));
                item.onclick = () => {
                    if (e.isDir) this.browseDir(fullPath);
                    else {
                        document.querySelectorAll('.fp-item').forEach(i => i.classList.remove('selected'));
                        item.classList.add('selected');
                        this.fpSelectedFile = fullPath;
                        document.getElementById('fp-selected').textContent = e.name;
                        document.getElementById('fp-confirm').disabled = false;
                    }
                };
                list.appendChild(item);
            });
        } catch (err) {
            console.error(err);
            App.clear(list);
            list.appendChild(App.el('div', { class: 'error', text: t('Failed to load') }));
        }
    },

    async start() {
        const ckpt = document.getElementById('conv-ckpt').value;
        const pth = document.getElementById('conv-pth').value;
        const avatarId = document.getElementById('conv-avatar-id').value.trim();
        if (!ckpt || !pth || !avatarId) return App.showToast(t('Select both files and a voice ID'), 'error');

        document.getElementById('converter-log').textContent = '';
        document.getElementById('converter-timer').style.display = 'block';
        document.getElementById('converter-post-actions').style.display = 'none';
        const logEl = document.getElementById('converter-log');
        const startTime = Date.now();
        const timerTask = setInterval(() => {
            const s = Math.floor((Date.now() - startTime) / 1000);
            document.getElementById('conv-time-val').textContent = `${Math.floor(s/60).toString().padStart(2,'0')}:${(s%60).toString().padStart(2,'0')}`;
        }, 1000);

        try {
            const query = new URLSearchParams({
                ckpt: ckpt,
                pth: pth,
                avatarId: avatarId,
                simplify: document.getElementById('conv-simplify').checked,
                quantize: document.getElementById('conv-quantize').checked,
                clean: document.getElementById('conv-clean').checked
            });

            const eventSource = new EventSource('/api/tts/converter/run?' + query.toString());
            eventSource.onmessage = (e) => {
                try {
                    const msg = JSON.parse(e.data);
                    const { type, data } = msg;

                    if (type === 'done') {
                        eventSource.close();
                        clearInterval(timerTask);
                        document.getElementById('converter-post-actions').style.display = 'flex';
                        document.getElementById('import-hint').style.display = 'block';
                        return;
                    }

                    if (type === 'log') {
                        logEl.appendChild(App.el('div', { text: data }));
                    } else if (type === 'warn') {
                        logEl.appendChild(App.el('div', { class: 'log-warn', text: data }));
                    } else if (type === 'error') {
                        logEl.appendChild(App.el('div', { class: 'log-err', text: data }));
                        App.showToast(t('Conversion failed'), 'error');
                    } else if (type === 'success') {
                        App.showToast(t('Model converted successfully'));
                    }

                    logEl.scrollTop = logEl.scrollHeight;
                } catch (err) {
                    console.error('SSE Error:', err, e.data);
                }
            };
            eventSource.onerror = (err) => { 
                console.error('SSE Connection Error:', err);
                eventSource.close(); 
                clearInterval(timerTask); 
            };
        } catch (err) { App.showToast(t('Failed to start conversion: {message}', { message: err.message }), 'error'); clearInterval(timerTask); }
    }
};

// Global exports for inline onclick
window.importReferenceAudio = async () => {
    const avatarId = document.getElementById('conv-avatar-id').value.trim();
    if (!avatarId) return App.showToast(t('Enter a voice ID'), 'error');
    
    // Using simple prompt/alert if showFilePicker is not refactored yet, 
    // but here we keep using the converter's own logic or App's global one.
    Converter.openFilePicker('*.wav', async (filePath) => {
        try {
            App.showLoading(t('Importing audio...'));
            const targetDir = `resources/avatars/${avatarId}/references`;
            const resp = await fetch(`/api/tts/fs/copy-file?sourcePath=${encodeURIComponent(filePath)}&targetDir=${encodeURIComponent(targetDir)}`, { method: 'POST' });
            if (!resp.ok) throw new Error(t('Import failed'));
            App.hideLoading();
            App.showToast(t('Imported successfully. Refresh the page to see the new reference audio in the voice library.'));
        } catch (err) { App.hideLoading(); App.showToast(t('Import failed: {message}', { message: err.message }), 'error'); }
    });
};
