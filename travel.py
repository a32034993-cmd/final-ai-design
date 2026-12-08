# -*- coding: utf-8 -*-
"""AI 互動地圖旅遊規劃師

可在 Google Colab 或 Hugging Face Space 執行：
- Colab：左側 🔑「Secrets」新增名稱為 Groq 的金鑰並開啟筆記本存取權，執行後點擊輸出的 gradio.live 連結。
- HF Space：在 Space 的 Settings → Secrets 新增名稱為 Groq 的金鑰。
"""

import os
import sys
import html
import json
import urllib.parse
from typing import Literal
import requests
import folium
import gradio as gr
import groq
from groq import Groq
from pydantic import BaseModel, Field, ValidationError, field_validator

# HF ZeroGPU Space 要求至少有一個 @spaces.GPU 函式；Colab / 本機沒有 spaces 套件就略過
try:
    import spaces

    @spaces.GPU
    def _dummy_gpu():
        pass
except ImportError:
    spaces = None

IN_COLAB = "google.colab" in sys.modules

# 讀取 Groq 金鑰：環境變數（HF Space Secrets）→ Colab Secrets
SECRET_NAME = "Groq"
MODEL_ID = "openai/gpt-oss-120b"

def _load_groq_key() -> str:
    key = os.getenv(SECRET_NAME, "") or os.getenv("GROQ_API_KEY", "")
    if key:
        return key
    if IN_COLAB:
        try:
            from google.colab import userdata
            return userdata.get(SECRET_NAME) or ""
        except Exception as e:  # 沒建立 Secret 或沒開啟筆記本存取權
            print(f"[travel] 無法從 Colab Secrets 讀取 '{SECRET_NAME}'：{e!r}")
    return ""

GROQ_API_KEY = _load_groq_key()

# 1. 定義 AI 結構化輸出格式 (Pydantic)
# LLM 偶爾會回傳大小寫不同、同義詞或中文的值，先正規化成固定選項，避免項目從畫面上消失
_STATUS_ALIASES = {
    "scheduled": "scheduled", "schedule": "scheduled", "itinerary": "scheduled", "main": "scheduled",
    "正式行程": "scheduled", "行程": "scheduled",
    "candidate": "candidate", "candidates": "candidate", "recommended": "candidate", "recommendation": "candidate",
    "optional": "candidate", "候選": "candidate", "推薦": "candidate", "口袋名單": "candidate",
}
_PLACE_TYPE_ALIASES = {
    "attraction": "attraction", "attractions": "attraction", "sight": "attraction", "sightseeing": "attraction",
    "spot": "attraction", "landmark": "attraction", "景點": "attraction",
    "food": "food", "restaurant": "food", "cafe": "food", "café": "food", "coffee": "food", "snack": "food",
    "dining": "food", "美食": "food", "餐廳": "food", "咖啡": "food", "小吃": "food",
    "shop": "shop", "shopping": "shop", "store": "shop", "souvenir": "shop", "商店": "shop", "伴手禮": "shop",
    "hotel": "hotel", "accommodation": "hotel", "lodging": "hotel", "hostel": "hotel", "bnb": "hotel",
    "住宿": "hotel", "飯店": "hotel", "民宿": "hotel",
}
_TRANSPORT_ALIASES = {
    "driving": "driving", "drive": "driving", "car": "driving", "taxi": "driving", "開車": "driving",
    "walking": "walking", "walk": "walking", "foot": "walking", "步行": "walking",
    "cycling": "cycling", "bike": "cycling", "bicycle": "cycling", "scooter": "cycling", "motorcycle": "cycling",
    "單車": "cycling", "機車": "cycling",
    "transit": "transit", "public transport": "transit", "public_transit": "transit", "bus": "transit",
    "metro": "transit", "train": "transit", "大眾運輸": "transit",
}

def _normalize_choice(value, aliases: dict, default: str) -> str:
    key = str(value or "").strip().lower()
    return aliases.get(key, default)

class LocationItem(BaseModel):
    day: int = Field(description="第幾天，從 1 開始，必須介於 1 到 total_days 之間")
    order: int = Field(description="當天造訪順序，從 1 開始連續編號")
    status: Literal["scheduled", "candidate"] = Field(description="狀態：'scheduled'(正式行程，顯示於地圖) 或 'candidate'(附近推薦口袋名單，未加入前不顯示於地圖)")
    place_type: Literal["attraction", "food", "shop", "hotel"] = Field(description="細分類型：'attraction'(景點)、'food'(美食/咖啡/小吃)、'shop'(伴手禮/商店)、'hotel'(住宿)")

    @field_validator("status", mode="before")
    @classmethod
    def _norm_status(cls, v):
        # 無法辨識時當作候選，避免錯誤項目直接進入正式行程
        return _normalize_choice(v, _STATUS_ALIASES, "candidate")

    @field_validator("place_type", mode="before")
    @classmethod
    def _norm_place_type(cls, v):
        return _normalize_choice(v, _PLACE_TYPE_ALIASES, "attraction")

    pass_by_hint: str = Field(description="順路經過時機或區域位置，例如 'Day 1 中午赤崁樓旁步行2分鐘'")
    time_slot: str = Field(description="建議時段，例如 '09:30 - 11:00'")
    suggested_duration: str = Field(description="AI 建議停留時間，例如 '90 分鐘' 或 '住一晚'")
    user_duration: str = Field(default="", description="使用者自訂停留時間")
    name: str = Field(description="景點、店家或住宿的完整正式名稱")
    lat: float = Field(description="精確緯度 (Latitude)")
    lng: float = Field(description="精確經度 (Longitude)")
    description: str = Field(description="特色介紹、網路口碑推薦亮點或房型特色（約 35-60 字）")
    needs_ticket: bool = Field(description="是否通常需要購票、預約或訂房")
    ticket_keyword: str = Field(description="搜尋票務或訂房的精準關鍵字")

class TravelPlan(BaseModel):
    title: str = Field(description="行程總標題（需反映最新天數，例如：台南三天兩夜慢活之旅）")
    summary: str = Field(description="整體行程建議")
    total_days: int = Field(description="行程總天數，例如當日來回為 1、兩天一夜為 2、三天兩夜為 3")
    is_overnight: bool = Field(description="是否為過夜行程（total_days >= 2 為 True，total_days == 1 為 False）")
    recommended_transport: Literal["driving", "walking", "cycling", "transit"] = Field(description="最適合交通方式：'driving'、'walking'、'cycling' 或 'transit'")
    transport_reason: str = Field(description="推薦該交通方式的原因（約 30-50 字）")
    items: list[LocationItem] = Field(description="包含正式行程與大量附近推薦口袋名單的完整清單")

    @field_validator("recommended_transport", mode="before")
    @classmethod
    def _norm_transport(cls, v):
        return _normalize_choice(v, _TRANSPORT_ALIASES, "driving")

# 2. 後端防呆正規化：確保天數範圍與每天造訪順序完全正確
def normalize_plan(plan: TravelPlan) -> TravelPlan:
    if plan.total_days < 1:
        plan.total_days = 1
    plan.is_overnight = (plan.total_days >= 2)

    cleaned_items = []
    for it in plan.items:
        # 修正超出總天數的異常 day 值
        if it.day < 1:
            it.day = 1
        elif it.day > plan.total_days:
            if it.status == "scheduled":
                continue  # 縮減天數時，移除超過指定總天數的正式行程
            else:
                it.day = plan.total_days
        cleaned_items.append(it)

    plan.items = cleaned_items

    # 重新整理每天 scheduled 項目的連續 order 編號
    for d in range(1, plan.total_days + 1):
        day_sched = [it for it in plan.items if it.status == "scheduled" and it.day == d]
        day_sched.sort(key=lambda x: x.order)
        for idx, it in enumerate(day_sched, start=1):
            it.order = idx

    return plan

# 3. 路由與連結輔助函式
def fetch_road_route(coords_latlng: list[list[float]], mode: str) -> tuple[list[list[float]], bool]:
    if len(coords_latlng) < 2:
        return coords_latlng, False
    osrm_profile = {"driving": "driving", "transit": "driving", "walking": "foot", "cycling": "cycling"}.get(mode, "driving")
    if osrm_profile == "foot":
        base_url = "https://routing.openstreetmap.de/routed-foot/route/v1/driving"
    elif osrm_profile == "cycling":
        base_url = "https://routing.openstreetmap.de/routed-bike/route/v1/driving"
    else:
        base_url = "https://router.project-osrm.org/route/v1/driving"

    coord_str = ";".join([f"{lng},{lat}" for lat, lng in coords_latlng])
    try:
        resp = requests.get(f"{base_url}/{coord_str}?overview=full&geometries=geojson", timeout=4)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("code") == "Ok" and data.get("routes"):
                return [[pt[1], pt[0]] for pt in data["routes"][0]["geometry"]["coordinates"]], True
    except Exception:
        pass
    return coords_latlng, False

def make_links_html(item: LocationItem) -> str:
    q_name = urllib.parse.quote(item.name)
    q_ticket = urllib.parse.quote(item.ticket_keyword or item.name)
    gmap = f'<a href="https://www.google.com/maps/search/?api=1&query={q_name}" target="_blank" style="color:#1a73e8;text-decoration:none;">📍 Google 地圖/評價</a>'
    if item.place_type == "hotel":
        booking = f'<a href="https://www.google.com/search?q={q_name}+訂房+Agoda+Booking" target="_blank" style="color:#7c3aed;font-weight:bold;text-decoration:none;">🏨 查房價/訂房</a>'
        return f"{gmap} &nbsp;|&nbsp; {booking}"
    if item.needs_ticket or item.place_type == "attraction":
        klook = f'<a href="https://www.klook.com/zh-TW/search/result/?query={q_ticket}" target="_blank" style="color:#ff5b00;font-weight:bold;text-decoration:none;">🎫 Klook 票務</a>'
        kkday = f'<a href="https://www.kkday.com/zh-tw/product/productlist?keyword={q_ticket}" target="_blank" style="color:#26bec9;font-weight:bold;text-decoration:none;">🎟️ KKday 票務</a>'
        return f"{gmap} &nbsp;|&nbsp; {klook} &nbsp;|&nbsp; {kkday}"
    return gmap

def get_type_meta(place_type: str):
    return {
        "attraction": ("🏛️ 景點", "blue", "camera", "#2196f3", "#e3f2fd"),
        "food": ("🍜 美食/咖啡", "orange", "cutlery", "#ff9800", "#fff3e0"),
        "shop": ("🛍️ 伴手禮/商店", "green", "shopping-bag", "#10b981", "#ecfdf5"),
        "hotel": ("🏨 住宿", "purple", "bed", "#8b5cf6", "#f5f3ff"),
    }.get(place_type, ("📍 地點", "blue", "info-sign", "#6b7280", "#f3f4f6"))

# 4. 整合式工作區（左側「滑鼠拖曳排序卡片」＋右側「即時同步地圖」）
def build_interactive_workspace_iframe(plan: TravelPlan, transport_mode: str, focus_idx: int = -1) -> str:
    indexed_items = list(enumerate(plan.items))
    scheduled = [(idx, it) for idx, it in indexed_items if it.status == "scheduled"]
    scheduled.sort(key=lambda x: (x[1].day, x[1].order))

    # 確保顯示從 Day 1 到 total_days 的所有天數容器（方便跨天拖曳）
    max_day = max(plan.total_days, max((it.day for _, it in scheduled), default=1))
    days = list(range(1, max_day + 1)) if scheduled or plan.total_days > 0 else [1]

    if not scheduled:
        m = folium.Map(location=[23.6978, 120.9605], zoom_start=7, tiles="Esri.WorldStreetMap")
    else:
        focus_item = next((it for idx, it in scheduled if idx == focus_idx), None)
        if focus_item:
            center_lat, center_lng, zoom_lvl = focus_item.lat, focus_item.lng, 16
        else:
            center_lat = sum(it.lat for _, it in scheduled) / len(scheduled)
            center_lng = sum(it.lng for _, it in scheduled) / len(scheduled)
            zoom_lvl = 14

        m = folium.Map(location=[center_lat, center_lng], zoom_start=zoom_lvl, tiles="Esri.WorldStreetMap")
        colors = ["#e63946", "#2a9d8f", "#457b9d", "#f4a261", "#8338ec", "#06d6a0", "#ef476f"]
        for d in days:
            pts = [[it.lat, it.lng] for _, it in scheduled if it.day == d]
            if len(pts) > 1:
                road_pts, is_routed = fetch_road_route(pts, transport_mode)
                dash = "8, 8" if (transport_mode == "transit" or not is_routed) else None
                folium.PolyLine(road_pts, color=colors[(d - 1) % len(colors)], weight=5, opacity=0.85, dash_array=dash).add_to(m)

        marker_js_refs = {}
        for idx, item in scheduled:
            is_focused = (idx == focus_idx)
            label, pin_color, icon_name, _, _ = get_type_meta(item.place_type)
            stay_txt = item.user_duration.strip() if item.user_duration.strip() else item.suggested_duration

            if is_focused:
                pin_color = "red"
                icon_name = "star"
                folium.CircleMarker(
                    location=[item.lat, item.lng],
                    radius=24,
                    color="#dc2626",
                    fill=True,
                    fill_color="#ef4444",
                    fill_opacity=0.25
                ).add_to(m)

            popup_html = f"""
            <div style="width:240px;font-family:sans-serif;line-height:1.45;">
                <span style="background:{'#fee2e2' if is_focused else '#e3f2fd'};color:#111;padding:2px 6px;border-radius:4px;font-size:11px;font-weight:bold;">
                    Day {item.day}-#{item.order} ｜ {label}
                </span>
                <h4 style="margin:6px 0 4px 0;color:#111;font-size:15px;">{html.escape(item.name)}</h4>
                <div style="font-size:11px;color:#0d6efd;margin-bottom:4px;">⏳ 停留：{html.escape(stay_txt)}</div>
                <p style="margin:0 0 8px 0;font-size:12px;color:#374151;">{html.escape(item.description)}</p>
                <div style="font-size:12px;border-top:1px solid #eee;padding-top:6px;">{make_links_html(item)}</div>
            </div>
            """
            marker = folium.Marker(
                location=[item.lat, item.lng],
                popup=folium.Popup(popup_html, max_width=260, show=is_focused),
                tooltip=f"Day {item.day}-#{item.order}: {item.name}",
                icon=folium.Icon(color=pin_color, icon=icon_name, prefix="fa")
            ).add_to(m)
            marker_js_refs[idx] = marker.get_name()

        map_var = m.get_name()
        refs_json = json.dumps(marker_js_refs)
        m.get_root().html.add_child(folium.Element(f"""
        <script>
        window.addEventListener('message', function(e) {{
            if (e.data && e.data.type === 'FOCUS_PIN') {{
                const refs = {refs_json};
                const mName = refs[String(e.data.idx)];
                if (mName && window[mName] && window['{map_var}']) {{
                    window['{map_var}'].flyTo(window[mName].getLatLng(), 16, {{ duration: 0.6 }});
                    setTimeout(() => window[mName].openPopup(), 450);
                }}
            }}
        }});
        </script>
        """))

    inner_map_srcdoc = html.escape(m.get_root().render())

    cards_parts = [f"""
    <div style="background:#f0f7ff; border-left:4px solid #1a73e8; padding:10px 12px; border-radius:6px; margin-bottom:10px;">
        <h3 style="margin:0 0 4px 0; font-size:16px; color:#111;">✨ {html.escape(plan.title)}（共 {plan.total_days} 天）</h3>
        <p style="margin:0 0 6px 0; font-size:12px; color:#333; line-height:1.45;">{html.escape(plan.summary)}</p>
        <div style="font-size:11px; color:#0b57d0; background:#e8f0fe; padding:5px 8px; border-radius:4px;">
            🚦 <b>AI 交通建議</b>：{html.escape(plan.transport_reason)}
        </div>
    </div>
    <div style="font-size:12px; color:#555; background:#fffbe6; border:1px solid #ffe58f; padding:6px 10px; border-radius:4px; margin-bottom:10px;">
        🖱️ <b>滑鼠拖曳操作</b>：按住卡片左側 <b>⋮⋮</b> 即可自由拖曳調整順序（支援跨天拖曳），放開後自動更新右側路線！點擊卡片可讓地圖飛過去放大。
    </div>
    """]

    for d in days:
        cards_parts.append(f"""
        <div class="day-block" style="margin-bottom:14px;">
            <div style="font-size:14px; font-weight:bold; color:#1e293b; border-bottom:2px solid #cbd5e1; padding-bottom:4px; margin-bottom:6px;">
                📅 Day {d}（地圖已顯示）
            </div>
            <div class="dropzone" data-day="{d}" style="min-height:52px; padding:6px; background:#f8fafc; border:1px dashed #94a3b8; border-radius:6px;">
        """)
        day_items = [x for x in scheduled if x[1].day == d]
        for idx, item in day_items:
            is_focused = (idx == focus_idx)
            label, _, _, border_c, badge_bg = get_type_meta(item.place_type)
            cards_parts.append(f"""
            <div class="trip-card" data-idx="{idx}" onclick="focusPin({idx}, this)" style="display:flex; align-items:flex-start; background:{'#fef2f2' if is_focused else '#fff'}; border:{'2px solid #dc2626' if is_focused else '1px solid #e2e8f0'}; border-left:5px solid {'#dc2626' if is_focused else border_c}; border-radius:6px; padding:9px 10px; margin-bottom:8px; box-shadow:0 1px 2px rgba(0,0,0,0.05); cursor:pointer;">
                <div class="drag-handle" title="按住拖曳移動" onclick="event.stopPropagation()" style="cursor:grab; padding:2px 9px 2px 0; color:#64748b; font-size:18px; user-select:none; line-height:1;">⋮⋮</div>
                <div style="flex:1;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div style="font-size:11px; color:#475569;">
                            <span class="order-badge" style="background:#1e293b; color:#fff; padding:1px 6px; border-radius:10px; font-weight:bold; margin-right:4px;">#{item.order}</span>
                            <b>⏰ {html.escape(item.time_slot)}</b> ｜
                            <span style="background:{badge_bg}; padding:1px 6px; border-radius:4px; color:#111; font-weight:bold;">{label}</span>
                        </div>
                        <button onclick="event.stopPropagation(); removeCard(this)" title="刪除此站點" style="background:none; border:none; color:#94a3b8; font-weight:bold; font-size:14px; cursor:pointer;" onmouseover="this.style.color='#ef4444'" onmouseout="this.style.color='#94a3b8'">✕</button>
                    </div>
                    <div style="font-size:14px; font-weight:bold; color:#0f172a; margin:4px 0;">{html.escape(item.name)}</div>
                    <div onclick="event.stopPropagation()" style="font-size:11px; color:#475569; background:#f1f5f9; padding:4px 7px; border-radius:4px; margin-bottom:5px; display:flex; align-items:center; gap:5px; flex-wrap:wrap;">
                        <span>⏳ 建議：<b>{html.escape(item.suggested_duration)}</b></span>
                        <span>｜自訂(選填)：</span>
                        <input type="text" class="dur-input" value="{html.escape(item.user_duration)}" placeholder="如: 2小時" onchange="syncOrderToParent()" style="width:75px; padding:2px 5px; border:1px solid #cbd5e1; border-radius:4px; font-size:11px;">
                    </div>
                    <div style="font-size:12px; color:#334155; line-height:1.4; margin-bottom:5px;">{html.escape(item.description)}</div>
                    <div onclick="event.stopPropagation()" style="font-size:11px;">{make_links_html(item)}</div>
                </div>
            </div>
            """)
        cards_parts.append("</div></div>")

    full_workspace_html = f"""<!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <script src="https://cdn.jsdelivr.net/npm/sortablejs@1.15.2/Sortable.min.js"></script>
        <style>
            * {{ box-sizing: border-box; }}
            body {{ margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: transparent; }}
            .container {{ display: flex; gap: 12px; height: 690px; }}
            .left-col {{ flex: 5; overflow-y: auto; padding-right: 6px; }}
            .right-col {{ flex: 6; height: 100%; }}
            .sortable-ghost {{ opacity: 0.4; background: #dbeafe !important; }}
            .trip-card:hover {{ border-color: #60a5fa !important; }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="left-col">
                {"".join(cards_parts)}
            </div>
            <div class="right-col">
                <iframe id="inner-map" srcdoc="{inner_map_srcdoc}" style="width:100%; height:100%; border:none; border-radius:8px; box-shadow:0 2px 8px rgba(0,0,0,0.12);"></iframe>
            </div>
        </div>
        <script>
            function focusPin(idx, cardEl) {{
                document.querySelectorAll('.trip-card').forEach(c => {{
                    c.style.background = '#fff';
                    c.style.borderColor = '#e2e8f0';
                }});
                if (cardEl) {{
                    cardEl.style.background = '#fef2f2';
                    cardEl.style.borderColor = '#dc2626';
                }}
                const mapFrame = document.getElementById('inner-map');
                if (mapFrame && mapFrame.contentWindow) {{
                    mapFrame.contentWindow.postMessage({{ type: 'FOCUS_PIN', idx: idx }}, '*');
                }}
            }}

            let syncSeq = 0;
            function syncOrderToParent() {{
                const zones = document.querySelectorAll('.dropzone');
                const cards = [];
                zones.forEach(z => {{
                    const day = parseInt(z.getAttribute('data-day'));
                    z.querySelectorAll('.trip-card').forEach((card, i) => {{
                        const order = i + 1;
                        const badge = card.querySelector('.order-badge');
                        if (badge) badge.textContent = '#' + order;
                        const durVal = card.querySelector('.dur-input')?.value || '';
                        cards.push({{
                            idx: parseInt(card.getAttribute('data-idx')),
                            day: day,
                            order: order,
                            user_duration: durVal
                        }});
                    }});
                }});
                try {{
                    const parentWin = window.parent;
                    const bridge = parentWin.document.querySelector('#drag_sync_bridge textarea, #drag_sync_bridge input');
                    if (!bridge) {{
                        console.warn('[travel] 找不到 #drag_sync_bridge，拖曳結果無法同步到後端');
                        return;
                    }}
                    // 依實際元素型別取對應的 value setter（textarea 與 input 不能混用）
                    const proto = bridge.tagName === 'TEXTAREA' ? parentWin.HTMLTextAreaElement.prototype : parentWin.HTMLInputElement.prototype;
                    const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
                    // 加上序號，確保即使順序與上次相同，值也會改變並觸發事件
                    syncSeq += 1;
                    setter.call(bridge, JSON.stringify({{ seq: Date.now() + '-' + syncSeq, cards: cards }}));
                    bridge.dispatchEvent(new Event('input', {{ bubbles: true }}));
                }} catch (err) {{
                    console.error('[travel] 拖曳同步失敗:', err);
                }}
            }}

            function removeCard(btn) {{
                const card = btn.closest('.trip-card');
                if (card) {{
                    card.remove();
                    syncOrderToParent();
                }}
            }}

            document.querySelectorAll('.dropzone').forEach(zone => {{
                new Sortable(zone, {{
                    group: 'itinerary-days',
                    handle: '.drag-handle',
                    animation: 150,
                    ghostClass: 'sortable-ghost',
                    onEnd: function() {{
                        syncOrderToParent();
                    }}
                }});
            }});
        </script>
    </body>
    </html>"""

    escaped_ws = html.escape(full_workspace_html)
    return f'<iframe srcdoc="{escaped_ws}" style="width:100%; height:700px; border:none;"></iframe>'

# 5. 渲染下方「附近推薦口袋名單」卡片展示
def build_candidates_html(plan: TravelPlan, filter_type: str = "all") -> str:
    indexed_items = list(enumerate(plan.items))
    candidates = [(idx, it) for idx, it in indexed_items if it.status == "candidate"]

    if not plan.is_overnight and filter_type == "all":
        candidates = [(idx, it) for idx, it in candidates if it.place_type != "hotel"]
    elif filter_type != "all":
        candidates = [(idx, it) for idx, it in candidates if it.place_type == filter_type]

    if not candidates:
        return "<div style='padding:14px; text-align:center; color:#666; background:#f9fafb; border-radius:6px;'>此分類目前無其他候選推薦，可切換分類篩選或請 AI 助理再多推薦！</div>"

    parts = ['<div style="display:grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap:10px; max-height:360px; overflow-y:auto; padding:4px;">']
    for _, c_item in candidates:
        label, _, _, border_c, badge_bg = get_type_meta(c_item.place_type)
        parts.append(f"""
        <div style="border:1px solid #e5e7eb; border-left:4px solid {border_c}; border-radius:6px; padding:10px 12px; background:#fff; box-shadow:0 1px 2px rgba(0,0,0,0.03);">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:4px;">
                <span style="font-size:12px; font-weight:bold; background:{badge_bg}; padding:2px 7px; border-radius:4px; color:#222;">{label} ｜ ⏳ {html.escape(c_item.suggested_duration)}</span>
                <span style="font-size:11px; color:#b45309; background:#fef3c7; padding:2px 7px; border-radius:4px;">🧭 {html.escape(c_item.pass_by_hint)}</span>
            </div>
            <div style="font-size:14px; font-weight:bold; color:#111; margin:5px 0;">{html.escape(c_item.name)}</div>
            <div style="font-size:12px; color:#4b5563; line-height:1.45; margin-bottom:6px;">{html.escape(c_item.description)}</div>
            <div style="font-size:12px;">{make_links_html(c_item)}</div>
        </div>
        """)
    parts.append("</div>")
    return "".join(parts)

# 6. 同步更新所有畫面與下拉選單
def refresh_all_ui(plan: TravelPlan, transport_mode: str, filter_type: str, focus_idx: int = -1):
    indexed_items = list(enumerate(plan.items))
    scheduled = [(idx, it) for idx, it in indexed_items if it.status == "scheduled"]
    scheduled.sort(key=lambda x: (x[1].day, x[1].order))

    candidates = [(idx, it) for idx, it in indexed_items if it.status == "candidate"]
    if not plan.is_overnight and filter_type == "all":
        candidates = [(idx, it) for idx, it in candidates if it.place_type != "hotel"]
    elif filter_type != "all":
        candidates = [(idx, it) for idx, it in candidates if it.place_type == filter_type]

    sched_choices = [(f"Day {it.day}-#{it.order} {it.name}", idx) for idx, it in scheduled]
    cand_choices = [(f"[{get_type_meta(it.place_type)[0]}] {it.name} ({it.pass_by_hint})", idx) for idx, it in candidates]

    default_sched = sched_choices[0][1] if sched_choices else None
    default_cand = cand_choices[0][1] if cand_choices else None

    return (
        plan.model_dump_json(),
        gr.update(choices=sched_choices, value=default_sched),
        gr.update(choices=cand_choices, value=default_cand),
        build_interactive_workspace_iframe(plan, transport_mode, focus_idx),
        build_candidates_html(plan, filter_type)
    )

# 7. 呼叫 Groq AI 規劃與微調（強化天數變更執行力）
def generate_or_update(user_text: str, current_plan_json: str, is_update: bool, current_transport: str, filter_type: str):
    if not GROQ_API_KEY:
        raise gr.Error("找不到 Groq API Key！Colab：左側 🔑 Secrets 新增名為 'Groq' 的金鑰並開啟存取權後重新執行；HF Space：在 Settings → Secrets 新增 'Groq'。")
    if not user_text.strip():
        raise gr.Error("請先輸入你的旅遊想法或微調指令！")

    client = Groq(api_key=GROQ_API_KEY)
    sys_msg = (
        "你是專業的台灣與全球在地旅遊規劃師，請全程使用繁體中文回答。"
        "請輸出結構化的 JSON，嚴格遵守以下規則："
        "1. 精準計算總天數（total_days）：例如一日遊為 1、兩天一夜為 2、三天兩夜為 3，依此類推。若 total_days >= 2 則 is_overnight=True，否則 False。"
        "2. 正式行程（status='scheduled'）：從 Day 1 到 Day {total_days} 的【每一天】都必須安排 3~5 個順暢、不繞路的核心景點與餐廳，"
        "不可出現某一天是空的，也不可出現 day > total_days 的項目！"
        "3. 大量附近口碑店家與順路景點（status='candidate', place_type 為 'food'、'shop' 或 'attraction'）："
        "請推薦 12~16 個網路高評價在地小吃、排隊名店、老宅咖啡廳、伴手禮店與順路小景點。"
        "4. 若為過夜行程（is_overnight=True），請額外推薦 3~4 間附近優質住宿（status='candidate', place_type='hotel'）。"
        "5. 【重要修改原則】：當使用者要求修改行程（尤其是增加天數、減少天數、改成 N 天幾夜）時，你必須優先徹底執行該修改指令："
        "若天數增加，請為新增的天數規劃全新且豐富的順路行程與住宿；若天數減少，請精簡合併並刪除超出新天數的行程，並同步更新 title 與 total_days。"
    )

    if is_update and current_plan_json:
        prompt = (
            f"現有行程 JSON：\n{current_plan_json}\n\n"
            f"【使用者最新修改指令】：{user_text}\n"
            f"請務必嚴格依照上述修改指令調整行程（若指令涉及更改天數，請重新設定 total_days 並完整重新分配每天 1 ~ total_days 的 scheduled 站點）。"
        )
    else:
        prompt = f"請根據以下想法幫我規劃完整旅遊行程（包含附近熱門名店與過夜住宿推薦）：\n{user_text}"

    try:
        res = client.chat.completions.create(
            model=MODEL_ID,
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "travel_plan",
                    "strict": False,
                    "schema": TravelPlan.model_json_schema()
                }
            },
            temperature=0.35,
        )
    except groq.AuthenticationError:
        raise gr.Error("Groq API Key 無效或已過期，請重新設定名為 'Groq' 的金鑰。")
    except groq.RateLimitError:
        raise gr.Error("Groq 使用額度或頻率已達上限，請稍等一下再試。")
    except groq.APITimeoutError:
        raise gr.Error("AI 回應逾時，請再按一次，或把需求寫得精簡一點。")
    except groq.APIConnectionError:
        raise gr.Error("無法連線到 Groq 服務，請檢查網路後再試。")
    except groq.APIStatusError as e:
        raise gr.Error(f"Groq 服務回傳錯誤（HTTP {e.status_code}），請稍後再試。")

    content = (res.choices[0].message.content or "").strip() if res.choices else ""
    if not content:
        raise gr.Error("AI 沒有回傳任何內容，請再試一次。")

    try:
        raw_plan = TravelPlan.model_validate_json(content)
    except ValidationError as e:
        print(f"[travel] AI 回傳格式不符：{e}\n--- raw ---\n{content[:2000]}")
        raise gr.Error("AI 回傳的行程格式不完整，請再按一次重新生成。")

    plan = normalize_plan(raw_plan)

    chosen_transport = plan.recommended_transport if not is_update else current_transport
    if chosen_transport not in ["driving", "walking", "cycling", "transit"]:
        chosen_transport = "driving"

    p_json, s_dd, c_dd, ws_html, cand_html = refresh_all_ui(plan, chosen_transport, filter_type, -1)
    return p_json, chosen_transport, s_dd, c_dd, ws_html, cand_html

# 8. 接收滑鼠拖曳後的順序同步事件
def on_drag_reorder(cards_json_str: str, current_plan_json: str, transport_mode: str, filter_type: str):
    if not cards_json_str or not current_plan_json:
        return gr.update(), gr.update(), gr.update(), gr.update()
    try:
        payload = json.loads(cards_json_str)
        cards_data = payload["cards"] if isinstance(payload, dict) else payload
        plan = TravelPlan.model_validate_json(current_plan_json)
        old_items = plan.items
        new_scheduled = []
        for entry in cards_data:
            orig_idx = int(entry["idx"])
            if 0 <= orig_idx < len(old_items):
                item = old_items[orig_idx].model_copy()
                item.status = "scheduled"
                item.day = int(entry["day"])
                item.order = int(entry["order"])
                item.user_duration = str(entry.get("user_duration", ""))
                new_scheduled.append(item)

        candidates = [it for it in old_items if it.status == "candidate"]
        plan.items = new_scheduled + candidates
        plan = normalize_plan(plan)

        p_json, s_dd, c_dd, ws_html, _ = refresh_all_ui(plan, transport_mode, filter_type, -1)
        return p_json, s_dd, c_dd, ws_html
    except Exception as e:
        print(f"[travel] 拖曳同步處理失敗：{e!r}")
        gr.Warning("拖曳後的順序同步失敗，請重新操作一次。")
        return gr.update(), gr.update(), gr.update(), gr.update()

# 9. 口袋名單加入 / 替換 / 篩選 / 交通切換
def action_promote_candidate(is_replace: bool, cand_idx, replace_sched_idx, current_plan_json: str, transport_mode: str, filter_type: str):
    if cand_idx is None or not current_plan_json:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

    plan = TravelPlan.model_validate_json(current_plan_json)
    c_i = int(cand_idx)
    if not (0 <= c_i < len(plan.items)):
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

    cand_item = plan.items[c_i].model_copy()
    cand_item.status = "scheduled"

    if is_replace and replace_sched_idx is not None and 0 <= int(replace_sched_idx) < len(plan.items):
        r_i = int(replace_sched_idx)
        target = plan.items[r_i]
        cand_item.day = target.day
        cand_item.order = target.order
        cand_item.time_slot = target.time_slot
        plan.items[r_i] = cand_item
        plan.items.pop(c_i)
        new_focus = r_i if r_i < c_i else r_i - 1
    else:
        if cand_item.place_type == "hotel":
            cand_item.time_slot = "晚間入住休息"
            day_list = [it for it in plan.items if it.status == "scheduled" and it.day == cand_item.day]
            cand_item.order = len(day_list) + 1
            plan.items[c_i] = cand_item
        else:
            cand_item.time_slot = f"順路安插 ({cand_item.pass_by_hint})"
            plan.items[c_i] = cand_item
            day_list = [it for it in plan.items if it.status == "scheduled" and it.day == cand_item.day]
            day_list.sort(key=lambda x: (x.order, 0 if x is cand_item else 1))
            for idx_o, it in enumerate(day_list, start=1):
                it.order = idx_o
        new_focus = c_i

    plan = normalize_plan(plan)
    return refresh_all_ui(plan, transport_mode, filter_type, new_focus)

def action_filter_change(filter_type: str, current_plan_json: str, transport_mode: str):
    if not current_plan_json:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    plan = TravelPlan.model_validate_json(current_plan_json)
    return refresh_all_ui(plan, transport_mode, filter_type, -1)

def action_transport_change(new_transport: str, current_plan_json: str):
    if not current_plan_json:
        return gr.update()
    plan = TravelPlan.model_validate_json(current_plan_json)
    return build_interactive_workspace_iframe(plan, new_transport, -1)

# 10. 建立 Gradio 網頁介面
default_plan = TravelPlan(title="尚未生成行程", summary="請在上方輸入旅遊想法並點擊「生成行程」。", total_days=1, is_overnight=False, recommended_transport="driving", transport_reason="尚未評估", items=[])
default_ws_html = build_interactive_workspace_iframe(default_plan, "driving", -1)

BRIDGE_CSS = "#drag_sync_bridge, .drag-sync-bridge { display: none !important; }"

# Gradio 6 把 theme / css 移到 launch()；舊版仍放在 Blocks()
_GR_MAJOR = int(gr.__version__.split(".")[0])
_style_kwargs = {"theme": gr.themes.Soft(), "css": BRIDGE_CSS}
_blocks_kwargs = {} if _GR_MAJOR >= 6 else _style_kwargs
_launch_kwargs = _style_kwargs if _GR_MAJOR >= 6 else {}

with gr.Blocks(title="AI 互動地圖旅遊規劃師", **_blocks_kwargs) as demo:
    gr.Markdown("## 🗺️ AI 互動地圖旅遊規劃網站（支援滑鼠自由拖曳排序）")
    plan_state = gr.State("")
    # 注意：不能用 visible=False —— Gradio 4 之後隱藏元件不會渲染進 DOM，iframe 內的 JS 會找不到它。
    # 改為正常渲染，再用 CSS（見 BRIDGE_CSS）藏起來。
    drag_sync_bridge = gr.Textbox(elem_id="drag_sync_bridge", elem_classes=["drag-sync-bridge"], show_label=False, container=False)

    with gr.Row():
        with gr.Column(scale=5):
            idea_box = gr.Textbox(
                label="💡 輸入你的旅遊想法",
                value="我想去台南中西區玩兩天一夜，喜歡老宅咖啡廳、歷史古蹟，晚上想逛夜市吃小吃，也推薦附近住宿。",
                lines=2
            )
            btn_gen = gr.Button("🚀 生成行程、附近口碑店家與住宿推薦", variant="primary")
        with gr.Column(scale=4):
            chat_box = gr.Textbox(
                label="💬 AI 助理微調（支援直接增減天數）",
                placeholder="例如：改成三天兩夜，第三天排安平區景點；或縮短成一日遊",
                lines=2
            )
            btn_upd = gr.Button("✨ 依指令調整行程", variant="secondary")
        with gr.Column(scale=3):
            transport_radio = gr.Radio(
                choices=[
                    ("🚗 開車/計程車", "driving"),
                    ("🚶 步行", "walking"),
                    ("🚲 單車/機車", "cycling"),
                    ("🚌 大眾運輸", "transit")
                ],
                value="driving",
                label="🚦 交通工具（切換自動重繪路線）",
                interactive=True
            )

    workspace_view = gr.HTML(default_ws_html)

    with gr.Group():
        gr.Markdown("### 📌 附近人氣店家、順路景點與住宿推薦（加入行程後才會顯示於上方地圖）")
        with gr.Row():
            filter_radio = gr.Radio(
                choices=[
                    ("全部推薦", "all"),
                    ("🍜 美食/咖啡", "food"),
                    ("🏛️ 順路景點", "attraction"),
                    ("🛍️ 伴手禮/商店", "shop"),
                    ("🏨 附近住宿", "hotel")
                ],
                value="all",
                label="分類篩選",
                scale=3
            )
            cand_dropdown = gr.Dropdown(label="選擇要加入的推薦項目", choices=[], scale=3)
            replace_dropdown = gr.Dropdown(label="若要替換，請選現有站點", choices=[], scale=2)
        with gr.Row():
            btn_add_cand = gr.Button("➕ 順路加入行程（同步顯示於地圖）", variant="primary", size="sm")
            btn_rep_cand = gr.Button("🔄 替換所選的現有站點", variant="secondary", size="sm")

        candidates_view = gr.HTML("<div style='padding:16px; color:#666;'>生成行程後，這裡會列出附近推薦美食、景點與住宿卡片。</div>")

    btn_gen.click(
        fn=lambda txt, st, tr, flt: generate_or_update(txt, st, False, tr, flt),
        inputs=[idea_box, plan_state, transport_radio, filter_radio],
        outputs=[plan_state, transport_radio, replace_dropdown, cand_dropdown, workspace_view, candidates_view]
    )
    btn_upd.click(
        fn=lambda txt, st, tr, flt: generate_or_update(txt, st, True, tr, flt),
        inputs=[chat_box, plan_state, transport_radio, filter_radio],
        outputs=[plan_state, transport_radio, replace_dropdown, cand_dropdown, workspace_view, candidates_view]
    )
    drag_sync_bridge.input(
        fn=on_drag_reorder,
        inputs=[drag_sync_bridge, plan_state, transport_radio, filter_radio],
        outputs=[plan_state, replace_dropdown, cand_dropdown, workspace_view]
    )
    filter_radio.change(
        fn=action_filter_change,
        inputs=[filter_radio, plan_state, transport_radio],
        outputs=[plan_state, replace_dropdown, cand_dropdown, workspace_view, candidates_view]
    )
    btn_add_cand.click(
        fn=lambda c_idx, s_idx, st, tr, flt: action_promote_candidate(False, c_idx, s_idx, st, tr, flt),
        inputs=[cand_dropdown, replace_dropdown, plan_state, transport_radio, filter_radio],
        outputs=[plan_state, replace_dropdown, cand_dropdown, workspace_view, candidates_view]
    )
    btn_rep_cand.click(
        fn=lambda c_idx, s_idx, st, tr, flt: action_promote_candidate(True, c_idx, s_idx, st, tr, flt),
        inputs=[cand_dropdown, replace_dropdown, plan_state, transport_radio, filter_radio],
        outputs=[plan_state, replace_dropdown, cand_dropdown, workspace_view, candidates_view]
    )
    transport_radio.change(
        fn=action_transport_change,
        inputs=[transport_radio, plan_state],
        outputs=[workspace_view]
    )

if __name__ == "__main__":
    if IN_COLAB:
        # share=True 產生 gradio.live 公開連結；debug=True 讓錯誤訊息顯示在 Colab 輸出
        demo.launch(share=True, debug=True, **_launch_kwargs)
    else:
        demo.launch(**_launch_kwargs)
