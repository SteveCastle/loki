import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react';

export default function usePalettePopover() {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const id = useId();
  // The taxonomy panel clips its children and can be docked at the very
  // bottom of the window. Keep the popup in the palette's DOM for outside
  // click handling, but use the browser's top layer to escape that clipping.
  useLayoutEffect(() => {
    const button = trigger.current;
    const menu = panel.current;
    if (!open || !button || !menu) return undefined;
    if ('showPopover' in menu && typeof menu.showPopover === 'function') {
      menu.setAttribute('popover', 'manual');
      menu.showPopover();
    }
    const position = () => {
      const anchor = button.getBoundingClientRect();
      const palette = button
        .closest('.ContextPalette')
        ?.getBoundingClientRect();
      // Keep the palette's primary action accessible alongside its options.
      if (
        palette &&
        (palette.right + menu.offsetWidth + 14 <= window.innerWidth ||
          palette.left >= menu.offsetWidth + 14)
      ) {
        const left =
          palette.right + menu.offsetWidth + 14 <= window.innerWidth
            ? palette.right + 6
            : palette.left - menu.offsetWidth - 6;
        menu.style.maxHeight = `${window.innerHeight - 16}px`;
        menu.style.left = `${left}px`;
        menu.style.top = `${Math.max(
          8,
          Math.min(anchor.top, window.innerHeight - menu.offsetHeight - 8)
        )}px`;
        return;
      }
      const below = window.innerHeight - anchor.bottom - 14;
      const above = anchor.top - 14;
      const up =
        (menu.classList.contains('video-index-fields') && above >= 155) ||
        (below < menu.scrollHeight && above > below);
      menu.style.maxHeight = `${Math.max(0, up ? above : below)}px`;
      menu.style.left = `${Math.max(
        8,
        Math.min(anchor.left, window.innerWidth - menu.offsetWidth - 8)
      )}px`;
      menu.style.top = `${
        up ? anchor.top - 6 - menu.offsetHeight : anchor.bottom + 6
      }px`;
    };
    position();
    const observer =
      typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver(position)
        : null;
    observer?.observe(button);
    observer?.observe(menu);
    window.addEventListener('resize', position);
    window.addEventListener('scroll', position, true);
    return () => {
      observer?.disconnect();
      window.removeEventListener('resize', position);
      window.removeEventListener('scroll', position, true);
    };
  }, [open]);

  useEffect(() => {
    if (!open) return undefined;
    const outside = (event: PointerEvent) => {
      if (!root.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener('pointerdown', outside, true);
    return () => document.removeEventListener('pointerdown', outside, true);
  }, [open]);

  return { open, setOpen, root, trigger, panel, id };
}
