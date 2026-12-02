(() => {
  const toggle = document.getElementById('menu-toggle');
  const sidebar = document.getElementById('sidebar');
  if (toggle && sidebar) {
    // aria-expanded tells screen readers whether the phone menu is open (Step 6).
    // Batch B: the closed phone menu is visibility:hidden (style.css), so its links cannot take focus. Opening moves
    // focus to the first link (the menu comes before the button in the page); closing with focus inside returns it
    // to the button, so focus is never left on a hidden link. On desktop the menu is never "open", so nothing moves.
    const setOpen = open => {
      const wasOpen = sidebar.classList.contains('mobile-open');
      const focusInside = sidebar.contains(document.activeElement);
      sidebar.classList.toggle('mobile-open', open);
      toggle.setAttribute('aria-expanded', String(open));
      if (open && !wasOpen) {
        const first = sidebar.querySelector('a[href]');
        if (first) first.focus();
      } else if (!open && wasOpen && focusInside) {
        toggle.focus();
      }
    };
    toggle.addEventListener('click', () => setOpen(!sidebar.classList.contains('mobile-open')));
    document.addEventListener('click', event => {
      if (!sidebar.contains(event.target) && !toggle.contains(event.target)) setOpen(false);
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && sidebar.classList.contains('mobile-open')) { setOpen(false); toggle.focus(); }
    });
  }
  document.querySelectorAll('input[type="file"]').forEach(input => {
    input.addEventListener('change', () => {
      const label = input.closest('.dropzone');
      if (!label) return;
      const bold = label.querySelector('strong');
      if (bold && input.files && input.files[0]) bold.textContent = input.files.length > 1 ? input.files.length + ' files selected' : input.files[0].name;
      if (input.hasAttribute('data-auto-upload') && input.files.length === 1) {
        label.classList.add('upload-pending');
        const status = input.form.querySelector('[data-upload-status]');
        status.textContent = 'Importing racing form…';
        status.hidden = false;
        input.form.requestSubmit();
      }
    });
    const zone = input.closest('.dropzone');
    if (!zone) return;
    // Dropping anywhere on the zone fills the input (not only on the small button).
    ['dragenter', 'dragover'].forEach(name => zone.addEventListener(name, event => {
      event.preventDefault();
      zone.classList.add('dragging');
    }));
    ['dragleave', 'drop'].forEach(name => zone.addEventListener(name, () => zone.classList.remove('dragging')));
    zone.addEventListener('drop', event => {
      event.preventDefault();
      if (!event.dataTransfer || !event.dataTransfer.files.length ||
          (!input.multiple && event.dataTransfer.files.length > 1)) return;
      input.files = event.dataTransfer.files;
      input.dispatchEvent(new Event('change'));
    });
  });
  const primaryModel = document.getElementById('research-model');
  document.querySelector('[data-print-report]')?.addEventListener('click', () => window.print());
  const comparisonModel = document.getElementById('research-compare');
  if (primaryModel && comparisonModel) {
    const syncModels = () => {
      if (comparisonModel.value === primaryModel.value) comparisonModel.value = '';
      for (const option of comparisonModel.options) {
        option.disabled = option.value !== '' && option.value === primaryModel.value;
      }
    };
    primaryModel.addEventListener('change', syncModels);
    syncModels();
  }
  // Batch uploads are processed synchronously: show that work is under way and block double submits.
  document.querySelectorAll('form[data-batch-form]').forEach(form => {
    form.addEventListener('submit', () => {
      const note = form.querySelector('.batch-progress');
      const button = form.querySelector('button[type="submit"]');
      if (note) note.hidden = false;
      if (button) button.disabled = true;
    });
  });
})();
