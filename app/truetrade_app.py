"""TrueTrade: check a secondhand-market proof photo for AI generation or AI edits (model 1 + model 2).

Run from the repository root:
  python -m app.truetrade_app            # http://127.0.0.1:7860
  python -m app.truetrade_app --share    # also a temporary public gradio.live link (this computer must stay on)

Model 1 verdict: src/models/model1_full_image/judge.py (same as app/model1_demo.py --local-checkpoint).
Model 2 (memo forgery, 재환): app/memo_judge.py, weights outputs/model2/model2_final.pth.
The page shows the more severe of the two; model 2 counts only when it found a memo.
"""

import argparse
import html

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw

from src.models.model1_full_image.judge import judge, load_models
from src.models.model1_full_image.local_detector import TILE

from app.memo_judge import judge_memo, load_memo_model

# Gradio 6.32 on Windows: re-uploading a photo already in its cache finishes the copy in a background
# task after replying, so the browser preview reads a half-written file (broken image). Copy first.
# shortcut: patches a gradio internal; drop it once gradio fixes upload_fn's force_move=False path.
_upload_fn = gr.routes.upload_fn


async def _upload_then_reply(*args, **kwargs):
    return await _upload_fn(*args, **{**kwargs, "force_move": True})


gr.routes.upload_fn = _upload_then_reply

HEAD = """
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css">
"""

# Light only: the page mirrors a light marketplace look, so Gradio's automatic dark mode is switched off.
JS = "() => { document.body.classList.remove('dark'); }"

CSS = """
:root, .gradio-container {
  --carrot: #FF6F0F; --carrot-press: #E85F00; --carrot-soft: #FFF2E8;
  --ink: #212124; --body: #4D5159; --muted: #868B94; --line: #EAEBEE; --surface: #F7F8FA;
  --pass: #1B9E5A; --pass-soft: #E8F6EE; --warn: #E89A00; --warn-soft: #FFF6E0; --bad: #E03B3B; --bad-soft: #FDECEC;
}
body, .gradio-container { background: #fff !important; font-family: "Pretendard Variable", Pretendard, system-ui, sans-serif !important; color: var(--ink); }
.gradio-container { max-width: 1120px !important; margin: 0 auto !important; padding: 0 20px 48px !important; word-break: keep-all; overflow-wrap: anywhere; }
.gradio-container .html-container { padding: 0 !important; }
footer { display: none !important; }

.tt-top { display: flex; align-items: center; gap: 10px; height: 64px; border-bottom: 1px solid var(--line); margin: 0 0 40px; }
.tt-mark { width: 30px; height: 30px; border-radius: 9px; background: var(--carrot); position: relative; flex: none; }
.tt-mark::after { content: ""; position: absolute; left: 9px; top: 7px; width: 8px; height: 13px; border: solid #fff; border-width: 0 3px 3px 0; transform: rotate(45deg); }
.tt-name { font-size: 19px; font-weight: 800; letter-spacing: -0.02em; }
.tt-top small { margin-left: auto; color: var(--muted); font-size: 13px; }

.tt-hero h1 { font-size: clamp(28px, 4.2vw, 40px); line-height: 1.25; font-weight: 800; letter-spacing: -0.03em; margin: 0 0 12px; }
.tt-hero p { font-size: 17px; line-height: 1.6; color: var(--body); margin: 0 0 28px; max-width: 34em; }

#tt-upload { border: 1.5px dashed #D1D3D8 !important; border-radius: 16px !important; background: var(--surface) !important; overflow: hidden; }
#tt-upload:focus-within { border-color: var(--carrot) !important; }
#tt-check { background: var(--carrot) !important; border: 0 !important; color: #fff !important; font-size: 17px !important; font-weight: 700 !important;
  border-radius: 10px !important; min-height: 54px !important; margin-top: 12px; }
#tt-check:hover { background: var(--carrot-press) !important; }
#tt-check:focus-visible, .gradio-container button:focus-visible { outline: 3px solid #FFB98A !important; outline-offset: 2px; }
.tt-hint { color: var(--muted); font-size: 14px; line-height: 1.6; margin-top: 12px; }

.tt-card { border: 1px solid var(--line); border-radius: 16px; padding: 28px; background: #fff; }
.tt-empty { background: var(--surface); border: 0; color: var(--muted); font-size: 16px; line-height: 1.7; min-height: 280px; display: flex; align-items: center; justify-content: center; text-align: center; }

.tt-track { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 8px; position: relative; }
.tt-track span { height: 10px; border-radius: 5px; background: var(--line); }
.tt-track.pass span:nth-child(1) { background: var(--pass); }
.tt-track.suspicious span:nth-child(2) { background: var(--warn); }
.tt-track.ai span:nth-child(3) { background: var(--bad); }
.tt-steps { display: grid; grid-template-columns: repeat(3, 1fr); font-size: 13px; color: var(--muted); margin-bottom: 22px; }
.tt-steps b { font-weight: 700; }
.tt-steps .on.pass { color: var(--pass); } .tt-steps .on.suspicious { color: var(--warn); } .tt-steps .on.ai { color: var(--bad); }
.tt-steps span:nth-child(2) { text-align: center; } .tt-steps span:nth-child(3) { text-align: right; }

.tt-verdict { font-size: clamp(24px, 3vw, 30px); font-weight: 800; letter-spacing: -0.03em; line-height: 1.3; margin: 0 0 10px; }
.tt-verdict.pass { color: var(--pass); } .tt-verdict.suspicious { color: #B57800; } .tt-verdict.ai { color: var(--bad); }
.tt-say { font-size: 16px; line-height: 1.65; color: var(--body); margin: 0 0 24px; }

.tt-rows { border-top: 1px solid var(--line); }
.tt-row { padding: 16px 0; border-bottom: 1px solid var(--line); }
.tt-row-head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; font-size: 15px; }
.tt-row-head strong { font-weight: 600; color: var(--ink); }
.tt-chip { font-size: 13px; font-weight: 700; padding: 3px 9px; border-radius: 6px; white-space: nowrap; }
.tt-chip.unknown { color: var(--muted); background: var(--surface); }
.tt-chip.pass { color: var(--pass); background: var(--pass-soft); } .tt-chip.suspicious { color: #9A6500; background: var(--warn-soft); } .tt-chip.ai { color: var(--bad); background: var(--bad-soft); }
.tt-bar { position: relative; height: 6px; border-radius: 3px; background: var(--surface); margin: 12px 0 6px; }
.tt-bar i { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 3px; background: var(--muted); }
.tt-bar i.suspicious { background: var(--warn); } .tt-bar i.ai { background: var(--bad); }
.tt-bar em { position: absolute; top: -4px; width: 2px; height: 14px; background: #C6C8CD; }
.tt-row small { font-size: 13px; color: var(--muted); }

.tt-next { margin-top: 20px; background: var(--surface); border-radius: 12px; padding: 16px 18px; font-size: 15px; line-height: 1.65; color: var(--body); }
.tt-next strong { display: block; color: var(--ink); margin-bottom: 4px; }
.tt-warn { margin-top: 12px; font-size: 14px; line-height: 1.6; color: #9A6500; background: var(--warn-soft); border-radius: 10px; padding: 12px 14px; }
.tt-caption { font-size: 14px; color: var(--muted); line-height: 1.6; margin: 8px 2px 0; }
.tt-foot { margin-top: 48px; padding-top: 20px; border-top: 1px solid var(--line); font-size: 13px; color: var(--muted); line-height: 1.7; }

@media (prefers-reduced-motion: no-preference) {
  .tt-track.pass span:nth-child(1), .tt-track.suspicious span:nth-child(2), .tt-track.ai span:nth-child(3) { animation: tt-fill .5s ease-out; transform-origin: left; }
  @keyframes tt-fill { from { transform: scaleX(0); } to { transform: scaleX(1); } }
}
@media (max-width: 760px) {
  .gradio-container { padding: 0 16px 40px !important; }
  .tt-card { padding: 20px; } .tt-top { margin-bottom: 28px; } .tt-top small { display: none; }
}
"""

COPY = {
    "pass": ("직접 찍은 사진으로 보여요",
             "AI로 만들거나 고친 흔적을 찾지 못했어요.",
             "만나서 거래할 때 물건 상태는 꼭 직접 확인하세요."),
    "suspicious": ("한 번 더 확인해 보세요",
                   "AI로 손댄 흔적이 조금 보여요. 진짜 사진이어도 이렇게 나올 수 있어요.",
                   "판매자에게 다른 각도에서 찍은 사진이나, 오늘 날짜를 적은 메모와 함께 찍은 사진을 요청해 보세요."),
    "ai": ("AI로 만들거나 고친 사진 같아요",
           "AI로 만든 흔적이 뚜렷해요.",
           "이 사진만 믿고 돈을 보내지 마세요. 직접 만나 실물을 확인한 뒤 거래하는 게 안전해요."),
}
LEVEL_KO = {"pass": "흔적 없음", "suspicious": "조금 보임", "ai": "뚜렷함"}
MEMO_KO = {"pass": "흔적 없음", "suspicious": "조금 보임", "ai": "뚜렷함", "unknown": "메모 없음"}
SEVERITY = {"pass": 0, "suspicious": 1, "ai": 2}
CAPTION = {
    "edit": "칸으로 표시한 곳은 카메라로 찍은 흔적(노이즈)이 없는 부분이에요. AI로 다시 그렸을 수 있어요. 모니터 화면을 찍은 부분도 표시될 수 있어요.",
    "gradcam": "색이 진한 곳은 판별기가 판단할 때 주로 본 부분이에요. 사진 전체를 AI로 만든 경우라서, 이 부분만 조작됐다는 뜻은 아니에요.",
    "memo": "네모 칸은 모델이 찾은 메모예요. 색이 진한 곳은 메모 판별기가 주로 본 부분이에요.",
}
# v6 tiles localise edits (top tile inside the edited box 96-98% of the time); Grad-CAM only shows where CLIP looked
IMAGE_LABEL = {"edit": "AI로 고쳤을 수 있는 부분", "gradcam": "판별기가 주로 본 곳 (조작 위치 아님)", "memo": "AI로 고쳤을 수 있는 메모"}
EMPTY = '<div class="tt-card tt-empty">왼쪽에 인증샷을 올리고<br>사진 확인하기를 눌러 주세요.</div>'


def bar(position, level, ticks):
    """position and ticks are 0-1 along the bar."""
    marks = "".join(f'<em style="left:{t * 100:.1f}%"></em>' for t in ticks)
    return f'<div class="tt-bar"><i class="{level}" style="width:{max(position, 0.02) * 100:.1f}%"></i>{marks}</div>'


def final_level(r, memo):
    """The more severe of model 1 and model 2; model 2 counts only when it found a memo."""
    return max(r["final"], memo["level"] if memo["found"] else "pass", key=SEVERITY.get)


def memo_row(memo):
    if not memo["found"]:
        return ('<div class="tt-row"><div class="tt-row-head"><strong>메모를 AI로 고쳤는지</strong>'
                '<span class="tt-chip unknown">메모 없음</span></div>'
                '<small>사진에서 메모를 찾지 못해서 이 항목은 판정에 넣지 않았어요.</small></div>')
    # logits on a bar from -10 to a bit past the AI threshold, like the edit score
    low, high = -10.0, memo["ai"] * 1.3
    at = lambda v: min(max((v - low) / (high - low), 0), 1)
    return (f'<div class="tt-row"><div class="tt-row-head"><strong>메모를 AI로 고쳤는지</strong>'
            f'<span class="tt-chip {memo["level"]}">{MEMO_KO[memo["level"]]}</span></div>'
            f'{bar(at(memo["logit"]), memo["level"], [at(memo["suspicious"]), at(memo["ai"])])}'
            f'<small>메모 위조 점수 {memo["logit"]:.1f} (의심 {memo["suspicious"]:.1f}부터, AI {memo["ai"]:.1f}부터)</small></div>')


def result_html(r, memo):
    final, clip, edit = final_level(r, memo), r["clip"], r["edit"]
    title, say, next_step = COPY[final]
    steps = "".join(f'<span class="{"on " + final if key == final else ""}"><b>{name}</b></span>'
                    for key, name in [("pass", "통과"), ("suspicious", "의심"), ("ai", "AI")])
    # v6 scores are logits; show them on a bar that ends a bit past the AI threshold
    edit_end = edit["ai"] * 1.3
    rows = (
        f'<div class="tt-row"><div class="tt-row-head"><strong>사진 전체를 AI가 만들었는지</strong>'
        f'<span class="tt-chip {clip["level"]}">{LEVEL_KO[clip["level"]]}</span></div>'
        f'{bar(clip["probability"], clip["level"], [clip["suspicious"], clip["ai"]])}'
        f'<small>AI로 만들었을 가능성 {clip["probability"]:.0%}</small></div>'
        f'<div class="tt-row"><div class="tt-row-head"><strong>사진 일부를 AI로 고쳤는지</strong>'
        f'<span class="tt-chip {edit["level"]}">{LEVEL_KO[edit["level"]]}</span></div>'
        f'{bar(min(max(edit["score"], 0) / edit_end, 1), edit["level"], [edit["suspicious"] / edit_end, edit["ai"] / edit_end])}'
        f'<small>편집 흔적 점수 {edit["score"]:.1f} (의심 {edit["suspicious"]:.1f}부터, AI {edit["ai"]:.1f}부터)</small></div>'
        + memo_row(memo)
    )
    warn = ""
    if min(edit["size"]) < 768:
        warn = ('<div class="tt-warn">사진이 작아서(짧은 변 {}px) 편집 흔적이 지워졌을 수 있어요. '
                '메신저로 받은 사진이라면 원본 화질로 다시 받아서 올려 주세요.</div>').format(min(edit["size"]))
    return (f'<div class="tt-card"><div class="tt-track {final}"><span></span><span></span><span></span></div>'
            f'<div class="tt-steps">{steps}</div>'
            f'<h2 class="tt-verdict {final}">{html.escape(title)}</h2><p class="tt-say">{html.escape(say)}</p>'
            f'<div class="tt-rows">{rows}</div>'
            f'<div class="tt-next"><strong>이렇게 해 보세요</strong>{html.escape(next_step)}</div>{warn}</div>')


def tint(image, strength, max_side=1200):
    """Wash the photo in the carrot colour where strength (0-1, any size) is high; the rest stays as shot."""
    scale = min(1.0, max_side / max(image.size))
    base = image.convert("RGB").resize((round(image.width * scale), round(image.height * scale)))
    mask = Image.fromarray((np.clip(strength, 0, 1) * 255).astype(np.uint8)).resize(base.size, Image.Resampling.BILINEAR)
    color = Image.new("RGB", base.size, (255, 111, 15))
    return Image.composite(color, base, mask.point(lambda v: int(v * 0.6)))


def memo_image(photo, memo, max_side=1200):
    """The photo with model 2's memo crop tinted by its Grad-CAM and outlined."""
    x0, y0, x1, y1 = memo["crop_px"]
    strength = np.zeros((photo.height, photo.width), np.float32)
    heat = np.asarray(Image.fromarray(memo["heat"]).resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR))
    strength[y0:y1, x0:x1] = np.clip(heat, 0, 1) ** 0.6
    image = tint(photo, strength, max_side)
    scale = image.width / photo.width
    ImageDraw.Draw(image).rectangle([x0 * scale, y0 * scale, x1 * scale, y1 * scale], outline=(255, 111, 15), width=4)
    return image


def explanation_kind(r, memo):
    # memo map when model 2 decided the verdict, or flagged the memo and model 1 has no map; else model 1's own
    flagged = memo["found"] and memo["level"] != "pass"
    if flagged and (SEVERITY[memo["level"]] > SEVERITY[r["final"]] or r["explanation_kind"] is None):
        return "memo"
    return r["explanation_kind"]


def explanation_image(r, kind, memo):
    """Same regions as the judge's explanation, drawn in one colour instead of a rainbow colormap."""
    if kind == "memo":
        return memo_image(r["edit_map"]["image"], memo)
    if kind == "edit":
        m, edit = r["edit_map"], r["edit"]
        strength = np.zeros((m["image"].height, m["image"].width), np.float32)
        for (x, y), z in zip(m["corners"], m["logits"]):
            value = float(np.clip((z - edit["suspicious"]) / max(edit["ai"] - edit["suspicious"], 1e-6), 0, 1))
            if z >= edit["suspicious"]:
                strength[y:y + TILE, x:x + TILE] = np.maximum(strength[y:y + TILE, x:x + TILE], 0.35 + 0.65 * value)
        return tint(m["image"], strength)
    if kind == "gradcam":
        return tint(r["edit_map"]["image"], np.clip(r["gradcam_map"], 0, 1) ** 0.6)  # Grad-CAM is mostly low values; lift them
    return None


def build_app(models, memo_model):
    def check(path):
        if not path:
            return '<div class="tt-card tt-empty">사진을 먼저 올려 주세요.</div>', gr.update(value=None, visible=False), ""
        r, memo = judge(models, path), judge_memo(memo_model, path)
        kind = explanation_kind(r, memo)
        caption = f'<p class="tt-caption">{CAPTION[kind]}</p>' if kind else ""
        return (result_html(r, memo), gr.update(value=explanation_image(r, kind, memo), visible=kind is not None,
                                                label=IMAGE_LABEL.get(kind)), caption)

    with gr.Blocks(title="TrueTrade 인증샷 확인") as app:
        gr.HTML('<header class="tt-top"><span class="tt-mark" aria-hidden="true"></span>'
                '<span class="tt-name">TrueTrade</span><small>중고거래 인증샷 AI 판별</small></header>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=300):
                gr.HTML('<section class="tt-hero"><h1>거래 전에,<br>인증샷부터 확인해요</h1>'
                        '<p>판매자에게 받은 사진을 올리면 AI로 만들었거나, 일부나 메모를 고친 사진인지 알려드려요.</p></section>')
                photo = gr.Image(type="filepath", sources=["upload", "clipboard"], label="인증샷", show_label=False,
                                 height=380, elem_id="tt-upload")
                button = gr.Button("사진 확인하기", variant="primary", elem_id="tt-check")
                gr.HTML('<p class="tt-hint">원본 사진일수록 정확해요. 사진을 줄이거나 캡처하지 말고 받은 그대로 올려 주세요.</p>')
            with gr.Column(scale=6, min_width=300):
                result = gr.HTML(EMPTY)
                explanation = gr.Image(label="판별 근거", visible=False, interactive=False, height=420)
                caption = gr.HTML("")
        gr.HTML('<footer class="tt-foot">이 결과는 참고용이에요. 판별이 틀릴 수 있으니 최종 판단은 직접 확인한 뒤에 해 주세요.<br>'
                '전체 생성 판별(CLIP), 부분 편집 판별(원본 해상도 스캔), 메모 판별 중 가장 심각한 결과를 보여 줘요.</footer>')
        button.click(check, photo, [result, explanation, caption])
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="also create a temporary public gradio.live link")
    args = parser.parse_args()
    theme = gr.themes.Base(primary_hue="orange", radius_size="lg",
                           font=[gr.themes.Font("Pretendard Variable"), "system-ui", "sans-serif"])
    build_app(load_models(device=args.device), load_memo_model(device=args.device)).launch(server_name="127.0.0.1", server_port=args.port, share=args.share,
                                                       theme=theme, css=CSS, head=HEAD, js=JS)


if __name__ == "__main__":
    main()
