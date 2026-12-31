// ============================================================
// SolTTS WebUI — Avatars Module
// Voice library management, editor, and reference audio field completion (Name/Language)
// ============================================================

const Avatars = {
    init() {
        document.getElementById('add-avatar-btn').addEventListener('click', () => this.openEditor());
        document.getElementById('cancel-avatar-btn').addEventListener('click', () => {
            document.getElementById('avatar-editor').style.display = 'none';
        });

        document.getElementById('add-reference-btn').addEventListener('click', () => {
            this.syncFromDOM();
            App.state.currentEditingAvatar.references.push({
                id: 'ref_' + Date.now(),
                name: '',
                language: '',
                audioPath: '',
                text: ''
            });
            this.renderReferences();
            this.updateDefaultRefDropdown();
        });

        document.getElementById('import-audio-btn').addEventListener('click', () => this.handleImportAudio());
        document.getElementById('save-avatar-btn').addEventListener('click', () => this.save());
    },

    renderList() {
        const body = document.getElementById('avatar-list-body');
        App.clear(body);
        if (!Array.isArray(App.state.avatars)) {
            const tr = App.el('tr', null, [App.el('td', { colspan: '4', text: t('Invalid voice list format') })]);
            body.appendChild(tr);
            return;
        }
        for (const a of App.state.avatars) {
            if (!a) continue;
            const id = App.getProp(a, 'id');
            const name = App.getProp(a, 'name');
            const refs = App.getProp(a, 'references') || [];
            const editBtn = App.el('button', { class: 'text-btn edit-btn', 'data-id': id, text: t('Edit') });
            const delBtn = App.el('button', { class: 'danger-btn delete-btn', 'data-id': id, text: t('Delete') });
            editBtn.addEventListener('click', () => this.openEditor(id));
            delBtn.addEventListener('click', () => this.delete(id));
            const tr = App.el('tr', null, [
                App.el('td', { 'data-label': t('ID') }, [App.el('code', { text: id })]),
                App.el('td', { 'data-label': t('Name') }, [App.el('strong', { text: name || t('Unnamed') })]),
                App.el('td', { 'data-label': t('Reference Audio'), text: t('{count} refs', { count: refs.length }) }),
                App.el('td', { 'data-label': t('Actions') }, [editBtn, delBtn])
            ]);
            body.appendChild(tr);
        }
    },

    async openEditor(avatarId = null) {
        const isNew = !avatarId;
        const editor = document.getElementById('avatar-editor');
        if (avatarId) {
            const avatar = App.state.avatars.find(a => App.getProp(a, 'id') === avatarId);
            if (!avatar) {
                App.showToast(t('Voice not found: {id}', { id: avatarId }), 'error');
                return;
            }
            App.state.currentEditingAvatar = JSON.parse(JSON.stringify(avatar));
            document.getElementById('editor-title').textContent = t('Edit Voice: {name}', { name: App.getProp(avatar, 'name') || avatarId });
            document.getElementById('edit-avatar-is-new').value = 'false';
        } else {
            App.state.currentEditingAvatar = { id: '', name: '', description: '', defaultReferenceId: 'default', references: [] };
            document.getElementById('editor-title').textContent = t('New Voice Configuration');
            document.getElementById('edit-avatar-is-new').value = 'true';
        }

        const form = document.getElementById('avatar-form');
        form.elements.Name.value = App.getProp(App.state.currentEditingAvatar, 'name') || '';
        form.elements.Description.value = App.getProp(App.state.currentEditingAvatar, 'description') || '';
        await this.loadIdOptions(App.getProp(App.state.currentEditingAvatar, 'id'), isNew);

        const idSelect = document.getElementById('edit-avatar-id');
        idSelect.onchange = () => this.renderReferences();

        this.renderReferences();
        this.updateDefaultRefDropdown();

        editor.style.display = 'block';
        editor.scrollIntoView({ behavior: 'smooth' });
    },

    async loadIdOptions(currentId, isNew) {
        const idSelect = document.getElementById('edit-avatar-id');
        try {
            const resp = await fetch('/api/tts/fs/avatars', { cache: 'no-cache' });
            const entries = await resp.json();
            const registeredIds = new Set(App.state.avatars.map(a => App.getProp(a, 'id')));

            const options = [];
            if (isNew) options.push({ value: '', label: t('— Select —') });
            entries.forEach(e => {
                if (isNew && registeredIds.has(e.id) && e.id !== currentId) return;
                const label = e.id + (e.valid ? ' ✓' : (!e.hasModel ? t(' ⚠ Missing model') : t(' ⚠ Missing voice directory')));
                options.push({ value: e.id, label, selected: e.id === currentId });
            });

            if (!isNew && currentId && !options.some(o => o.value === currentId)) {
                options.unshift({ value: currentId, label: currentId, selected: true });
            }
            App.setOptions(idSelect, options);
            idSelect.disabled = !isNew;
        } catch (err) {
            App.setOptions(idSelect, currentId
                ? [{ value: currentId, label: currentId, selected: true }]
                : [{ value: '', label: t('Load failed') }]);
        }
    },

    renderReferences() {
        const container = document.getElementById('reference-list-container');
        const refs = App.getProp(App.state.currentEditingAvatar, 'references') || [];
        const avatarId = document.getElementById('edit-avatar-id').value;

        App.clear(container);
        refs.forEach((r, idx) => {
            const rid = App.getProp(r, 'id') || '';
            const rname = App.getProp(r, 'name') || '';
            const rlang = App.getProp(r, 'language') || '';
            const rpath = App.getProp(r, 'audioPath') || '';
            const rtext = App.getProp(r, 'text') || '';
            const hintText = this.extractTextHint(rpath);

            const idInput = App.el('input', { type: 'text', class: 'ref-id', placeholder: 'default' });
            idInput.value = rid;
            const nameInput = App.el('input', { type: 'text', class: 'ref-name', placeholder: 'Display name' });
            nameInput.value = rname;
            const langSelect = App.el('select', { class: 'ref-lang styled-select' });
            App.setOptions(langSelect, [
                { value: '', label: t('Auto / unspecified'), selected: rlang === '' },
                { value: 'zh', label: t('Chinese (zh)'), selected: rlang === 'zh' },
                { value: 'en', label: t('English (en)'), selected: rlang === 'en' },
                { value: 'ja', label: t('Japanese (ja)'), selected: rlang === 'ja' }
            ]);
            const pathSelect = App.el('select', { class: 'ref-path styled-select' });
            App.setOptions(pathSelect, [{ value: rpath, label: rpath || t('(Select file)'), selected: true }]);
            const hintEl = App.el('div', { class: 'ref-path-hint', title: t('Click to copy filename'), text: hintText });
            const textInput = App.el('input', { type: 'text', class: 'ref-text' });
            textInput.value = rtext;
            const removeBtn = App.el('button', { type: 'button', class: 'danger-btn remove-ref-btn', text: t('Remove') });

            const item = App.el('div', { class: 'reference-item', dataset: { idx: String(idx) } }, [
                App.el('div', { class: 'field-row' }, [
                    App.el('div', { class: 'field' }, [App.el('label', { text: 'ID' }), idInput]),
                    App.el('div', { class: 'field' }, [App.el('label', { text: 'Name' }), nameInput]),
                    App.el('div', { class: 'field' }, [App.el('label', { text: 'Language' }), langSelect])
                ]),
                App.el('div', { class: 'field' }, [
                    App.el('label', { text: 'Audio File (AudioPath)' }), pathSelect, hintEl
                ]),
                App.el('div', { class: 'field' }, [App.el('label', { text: 'Text (Text)' }), textInput]),
                removeBtn
            ]);
            container.appendChild(item);
        });

        this.bindRefEvents(avatarId);
    },

    bindRefEvents(avatarId) {
        const container = document.getElementById('reference-list-container');
        if (avatarId) {
            fetch('/api/tts/fs/avatars/' + encodeURIComponent(avatarId) + '/references')
                .then(r => r.json())
                .then(files => {
                    container.querySelectorAll('.ref-path').forEach(sel => {
                        const val = sel.value;
                        const opts = [{ value: '', label: t('(Select file)') }].concat(files.map(f => ({ value: f, label: f, selected: f === val })));
                        App.setOptions(sel, opts);
                        sel.onchange = () => {
                            const item = sel.closest('.reference-item');
                            const extracted = this.extractTextHint(sel.value);
                            item.querySelector('.ref-path-hint').textContent = extracted;
                            const textInput = item.querySelector('.ref-text');
                            if (extracted && !textInput.value.trim()) textInput.value = extracted;
                        };
                    });
                });
        }

        container.querySelectorAll('.ref-path-hint').forEach(hint => {
            hint.onclick = () => {
                const hintText = hint.textContent.trim();
                if (hintText) navigator.clipboard.writeText(hintText).then(() => App.showToast(t('Copied: {text}', { text: hintText })));
            };
        });

        container.querySelectorAll('.ref-id').forEach(input => {
            input.oninput = () => {
                const idx = input.closest('.reference-item').dataset.idx;
                App.state.currentEditingAvatar.references[idx].id = input.value;
                this.updateDefaultRefDropdown();
            };
        });

        container.querySelectorAll('.remove-ref-btn').forEach(btn => {
            btn.onclick = () => {
                this.syncFromDOM();
                const idx = btn.closest('.reference-item').dataset.idx;
                App.state.currentEditingAvatar.references.splice(idx, 1);
                this.renderReferences();
                this.updateDefaultRefDropdown();
            };
        });
    },

    syncFromDOM() {
        const container = document.getElementById('reference-list-container');
        container.querySelectorAll('.reference-item').forEach(item => {
            const idx = item.dataset.idx;
            const ref = App.state.currentEditingAvatar.references[idx];
            if (!ref) return;
            ref.id = item.querySelector('.ref-id').value;
            ref.name = item.querySelector('.ref-name').value;
            ref.language = item.querySelector('.ref-lang').value;
            ref.audioPath = item.querySelector('.ref-path').value;
            ref.text = item.querySelector('.ref-text').value;

            // Compat for PascalCase (ensure consistency for saving)
            ref.Id = ref.id; ref.Name = ref.name; ref.Language = ref.language;
            ref.AudioPath = ref.audioPath; ref.Text = ref.text;
        });
    },

    updateDefaultRefDropdown() {
        const select = document.getElementById('avatar-form').elements.DefaultReferenceId;
        const refs = App.state.currentEditingAvatar.references || [];
        const current = App.getProp(App.state.currentEditingAvatar, 'defaultReferenceId') || 'default';
        App.setOptions(select, refs.length === 0
            ? [{ value: 'default', label: 'default', selected: true }]
            : refs.map(r => ({ value: r.id, label: r.name || r.id, selected: r.id === current })));
    },

    extractTextHint(filename) {
        if (!filename) return '';
        return filename.replace(/\.[^.]+$/, '').replace(/^【[^】]*】/, '').trim();
    },

    async save() {
        this.syncFromDOM();
        const form = document.getElementById('avatar-form');
        const elements = form.elements;

        const updated = {
            id: elements['Id'].value,
            name: elements['Name'].value,
            description: elements['Description'].value,
            defaultReferenceId: elements['DefaultReferenceId'].value || 'default',
            references: App.state.currentEditingAvatar.references
        };

        App.showLoading(t('Saving voice and reloading configuration...'));
        try {
            const resp = await fetch('/api/tts/avatars', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(updated)
            });
            if (resp.ok) {
                App.showToast(t('Voice saved successfully'));
                document.getElementById('avatar-editor').style.display = 'none';
                await App.fetchAll();
            } else {
                const res = await resp.json();
                throw new Error(res.message || t('Save failed'));
            }
        } catch (e) { App.showToast(t('Save error: {message}', { message: e.message }), 'error'); }
        finally { App.hideLoading(); }
    },

    async handleImportAudio() {
        const avatarId = document.getElementById('edit-avatar-id').value;
        if (!avatarId) return App.showToast(t('Select a voice ID first'), 'error');

        Converter.openFilePicker('*.wav', async (filePath) => {
            try {
                App.showLoading(t('Importing audio file...'));
                const targetDir = `resources/avatars/${avatarId}/references`;
                const resp = await fetch(`/api/tts/fs/copy-file?sourcePath=${encodeURIComponent(filePath)}&targetDir=${encodeURIComponent(targetDir)}`, { method: 'POST' });
                if (!resp.ok) throw new Error(t('File copy failed'));
                
                App.hideLoading();
                App.showToast(t('File imported into the references directory. Refreshing list...'));
                
                // Refresh file list (rebind dropdown)
                this.bindRefEvents(avatarId);
            } catch (err) { 
                App.hideLoading(); 
                App.showToast(t('Import failed: {message}', { message: err.message }), 'error'); 
            }
        });
    },

    async delete(id) {
        if (!confirm(t('Delete the configuration for voice [{id}]? This does not remove physical model files.', { id }))) return;
        App.showLoading(t('Deleting voice...'));
        try {
            const resp = await fetch(`/api/tts/avatars/${id}`, { method: 'DELETE' });
            if (resp.ok) {
                App.showToast(t('Deleted successfully'));
                await App.fetchAll();
            } else {
                const res = await resp.json();
                throw new Error(res.message || t('Delete failed'));
            }
        } catch (e) { App.showToast(t('Error: {message}', { message: e.message }), 'error'); }
        finally { App.hideLoading(); }
    }
};
