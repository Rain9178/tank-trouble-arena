"""Read rendered pixels without scrolling or taking compositor screenshots."""
import base64


def capture_canvas(canvas,timeout_ms=5000):
    data_url = canvas.evaluate("""element => new Promise(resolve => {
        requestAnimationFrame(() => {
            // WebGL drawing buffers can be cleared after composition. Read in-frame.
            const copy = document.createElement('canvas');
            const rect = element.getBoundingClientRect();
            copy.width = Math.round(rect.width);
            copy.height = Math.round(rect.height);
            const context = copy.getContext('2d');
            context.fillStyle = '#ffffff';
            context.fillRect(0, 0, copy.width, copy.height);
            context.drawImage(element, 0, 0, copy.width, copy.height);
            // The official player panel is a separate canvas layered over the game.
            for (const panel of document.querySelectorAll('#playerPanel canvas')) {
                const overlay = panel.getBoundingClientRect();
                if (!overlay.width || !overlay.height) continue;
                if (overlay.right <= rect.left || overlay.left >= rect.right ||
                    overlay.bottom <= rect.top || overlay.top >= rect.bottom) continue;
                context.drawImage(panel, overlay.left - rect.left, overlay.top - rect.top,
                                  overlay.width, overlay.height);
            }
            resolve(copy.toDataURL('image/png'));
        });
    })""", timeout=timeout_ms)
    prefix = 'data:image/png;base64,'
    if not data_url.startswith(prefix):
        raise RuntimeError('游戏画布没有返回有效像素，控制已停止。')
    return base64.b64decode(data_url[len(prefix):], validate=True)


def install_control_key_guard(page):
    # Preserve the game's keydown handlers while suppressing browser page scrolling.
    page.evaluate('''() => {
        if (window.__tankAgentScrollGuard) return;
        window.__tankAgentScrollGuard = true;
        const controls = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space']);
        document.addEventListener('keydown', event => {
            if (event.target.closest?.('#tta-leaderboard')) return;
            if (controls.has(event.code)) event.preventDefault();
        }, {capture: true});
    }''')
