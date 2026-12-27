// vizPreviewFormats is populated by vizPreviewHandler from the server registry.
function vizPreviewFormat(path) {
  if (!path) return;
  if (/^https?:\/\//i.test(path)) path = path.split(/[?#]/, 1)[0];
  return vizPreviewFormats[path.slice(path.lastIndexOf('.')).toLowerCase()];
}

(() => {
  // Keep offscreen grids and closed pickers from retaining video decoders.
  const visibility = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
      if (target.isConnected) target.visible = isIntersecting;
    }
  });

  customElements.define('viz-preview', class extends HTMLElement {
    static observedAttributes = ['path'];

    connectedCallback() {
      visibility.observe(this);
    }

    disconnectedCallback() {
      visibility.unobserve(this);
      this.visible = false;
    }

    set visible(value) {
      this.inView = value;
      this.render();
    }

    attributeChangedCallback(name, before, after) {
      if (this.inView && before !== after) this.render();
    }

    clear() {
      const media = this.firstElementChild;
      if (media) {
        media.onerror = media.onloadedmetadata = null;
        media.removeAttribute('src');
        if (media instanceof HTMLMediaElement) media.load();
      }
      this.replaceChildren();
    }

    render() {
      const path = this.getAttribute('path');
      if (!path || !this.inView) {
        this.clear();
        if (!path) this.textContent = this.getAttribute('placeholder') || '';
        return;
      }

      const tile = this.hasAttribute('tile');
      const format = vizPreviewFormat(path);
      const original = '/media/file?path=' + encodeURIComponent(path);
      const thumb = '/media/thumbnail?path=' + encodeURIComponent(path) + '&cache=thumbnail_path_600';
      const sources = [];
      const audio = format?.mime.startsWith('audio/');
      if (audio) {
        // Audio has no image thumbnail. Ogg can also contain a video track.
        if (!tile && format.thumbnail === 'video') sources.push(['video', original]);
        if (!tile) sources.push(['audio', original]);
      } else if (this.hasAttribute('direct')) {
        const tag = this.getAttribute('direct') === 'video' ? 'video' : 'img';
        sources.push([tag, /^https?:\/\//i.test(path) ? path : original]);
      } else if (format?.thumbnail === 'video') {
        const native = format.mime.startsWith('image/') ? 'img' : 'video';
        const playable = native === 'img' || document.createElement('video').canPlayType(format.mime);
        if (!tile && playable) sources.push([native, original]);
        sources.push(['video', thumb]);
        if (tile && playable) sources.push([native, original]);
      } else {
        sources.push(['img', thumb]);
        if (format) sources.push(['img', original]);
      }

      const next = () => {
        this.clear();
        if (!sources.length) {
          this.textContent = audio ? 'Audio · ' + path.slice(path.lastIndexOf('.') + 1).toUpperCase() : 'Preview unavailable';
          return;
        }
        const [tag, url] = sources.shift();
        const media = document.createElement(tag);
        if (tag === 'video') {
          media.muted = media.playsInline = true;
          media.autoplay = media.loop = !this.hasAttribute('still');
          media.onloadedmetadata = () => {
            // A one-frame GIF can produce a 40ms MP4 stuck in repeated
            // seeks. Let the native decoder show very short GIFs instead.
            if (!media.videoWidth || (tile && format?.mime === 'image/gif' && media.duration < 0.15)) next();
          };
        } else if (tag === 'audio') {
          media.controls = true;
          media.preload = 'metadata';
        } else {
          media.alt = '';
        }
        media.onerror = next;
        this.append(media);
        media.src = url;
      };
      next();
    }
  });
})();
