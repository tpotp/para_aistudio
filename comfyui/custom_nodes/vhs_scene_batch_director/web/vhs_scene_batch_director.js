import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";
import { api } from "../../scripts/api.js";

const NODE_NAME = "VHSScenePromptDirector";
const LOADER_NAME = "VHSSceneLoadVideoFFmpegPath";
const MAX_UI_PROMPTS = 2000;
const DYNAMIC_PREFIX = "prompt_";
const DEFAULT_PAGE_SIZE = 25;

function getWidget(node, name) {
    return node?.widgets?.find((w) => w.name === name || w._vhsId === name);
}

function getWidgetValue(node, name, fallback = undefined) {
    const w = getWidget(node, name);
    return w !== undefined ? w.value : fallback;
}

function setWidgetValue(node, name, value) {
    const w = getWidget(node, name);
    if (!w) return false;
    if (w.value === value) return false;
    w.value = value;
    return true;
}

function normalizePromptDirectorWidgets(node) {
    const normalize = (name, isValid, fallback) => {
        const widget = getWidget(node, name);
        if (widget && !isValid(widget.value)) widget.value = fallback;
    };

    normalize("prompt_mode", (value) => value === "per_scene" || value === "per_batch", "per_scene");
    normalize("auto_sync_from_vhs", (value) => typeof value === "boolean", true);
    normalize("on_overflow", (value) => value === "hold_last" || value === "loop", "hold_last");
    normalize("on_empty_prompt", (value) => value === "reuse_previous" || value === "allow_empty", "reuse_previous");
    normalize("reset", (value) => typeof value === "boolean", false);
}

function hideWidget(widget) {
    if (!widget) return;
    widget.type = "hidden";
    widget.hidden = true;
    widget.computeSize = () => [0, -4];
    widget.draw = () => {};
    if (widget.inputEl) {
        widget.inputEl.style.display = "none";
    }
}

function getUpstreamNode(node, inputName) {
    const graph = node?.graph || app.graph;
    if (!graph || !node?.inputs) return null;
    const inp = node.inputs.find((i) => i.name === inputName);
    if (!inp || inp.link == null) return null;
    const link = graph.links?.[inp.link];
    if (!link) return null;
    return graph.getNodeById(link.origin_id) || null;
}

function resolveIntInput(node, inputName, fallback) {
    const up = getUpstreamNode(node, inputName);
    if (up) {
        const val = parseInt(getWidgetValue(up, "value", fallback), 10);
        if (!isNaN(val)) return val;
    }
    const raw = parseInt(getWidgetValue(node, inputName, fallback), 10);
    return isNaN(raw) ? fallback : raw;
}

function readPromptStore(node) {
    if (!node) return { prompts: [""], active_count: 1 };
    const propStore = node.properties?.prompts_store;
    if (propStore && Array.isArray(propStore.prompts) && propStore.prompts.length > 0) {
        const hasText = propStore.prompts.some((p) => typeof p === "string" && p.trim().length > 0);
        if (hasText) {
            return {
                prompts: propStore.prompts.map((x) => String(x ?? "")),
                active_count: Math.max(1, parseInt(propStore.active_count ?? propStore.prompts.length, 10) || propStore.prompts.length),
            };
        }
    }
    const w = getWidget(node, "prompts_json");
    if (w && w.value) {
        try {
            const parsed = typeof w.value === "string" ? JSON.parse(w.value) : w.value;
            if (Array.isArray(parsed) && parsed.length > 0) {
                return { prompts: parsed.map((x) => String(x ?? "")), active_count: parsed.length };
            }
            if (parsed && typeof parsed === "object" && Array.isArray(parsed.prompts) && parsed.prompts.length > 0) {
                return {
                    prompts: parsed.prompts.map((x) => String(x ?? "")),
                    active_count: Math.max(1, parseInt(parsed.active_count ?? parsed.prompts.length, 10) || parsed.prompts.length),
                };
            }
        } catch (_) {}
    }
    if (propStore && Array.isArray(propStore.prompts) && propStore.prompts.length > 0) {
        return {
            prompts: propStore.prompts.map((x) => String(x ?? "")),
            active_count: Math.max(1, parseInt(propStore.active_count ?? propStore.prompts.length, 10) || propStore.prompts.length),
        };
    }
    return { prompts: [""], active_count: 1 };
}

function writePromptStore(node, prompts, activeCount) {
    if (!node) return;
    const cleanPrompts = Array.isArray(prompts) ? prompts.map((x) => String(x ?? "")) : [""];
    const count = Math.max(1, parseInt(activeCount ?? cleanPrompts.length, 10) || cleanPrompts.length);
    node.properties = node.properties || {};
    node.properties.prompts_store = { prompts: cleanPrompts, active_count: count };
    const w = getWidget(node, "prompts_json");
    if (w) {
        w.value = JSON.stringify({ prompts: cleanPrompts, active_count: count });
    }
}

function findSceneNodes(node) {
    const graph = node?.graph || app.graph;
    const batchManager = getUpstreamNode(node, "meta_batch");
    let loader = getUpstreamNode(node, "video_info");
    if (loader && loader.type === "VHS_VideoInfo") {
        loader = getUpstreamNode(loader, "video_info") || loader;
    }
    if ((!loader || loader.type !== LOADER_NAME) && batchManager && graph) {
        const out = batchManager.outputs?.[0];
        if (out?.links?.length) {
            for (const linkId of out.links) {
                const link = graph.links?.[linkId];
                if (!link) continue;
                const target = graph.getNodeById(link.target_id);
                if (target && target.type === LOADER_NAME) {
                    loader = target;
                    break;
                }
            }
        }
    }
    return { batchManager, loader };
}

function updateSummaryText(node) {
    const plan = node._vhsScenePlan;
    const maxFpb = getWidgetValue(node, "max_frames_per_batch", 145);
    const longOv = getWidgetValue(node, "long_scene_overlap", 22);
    const scOv = getWidgetValue(node, "scene_overlap", 0);
    if (plan?.ok) {
        node._vhsSummaryText = `✂️ ${plan.loaded_frame_count}f @ ${Number(plan.loaded_fps).toFixed(2)}fps | ${plan.total_scenes} Escenas → ${plan.total_batches} Batches (max:${maxFpb}, ovL:${longOv}, ovE:${scOv})`;
    } else if (node._vhsSceneDetecting) {
        node._vhsSummaryText = "🔍 Detectando escenas del video...";
    } else {
        const totalF = getWidgetValue(node, "total_frames", 0);
        const fps = Number(getWidgetValue(node, "fps", 24.0)).toFixed(2);
        node._vhsSummaryText = `✂️ ${totalF}f @ ${fps}fps | max:${maxFpb} ovL:${longOv} ovE:${scOv} (pulsa Detectar Escenas)`;
    }
    app.graph?.setDirtyCanvas(true, false);
}

function ensureControlWidgets(node) {
    let btnSync = getWidget(node, "vhs_scene_detect_btn");
    if (!btnSync) {
        btnSync = node.addWidget("button", "🔍 Detectar Escenas y Sincronizar", null, () => {
            node._vhsLastSceneSig = null;
            syncFromSceneLoader(node, true);
        });
        btnSync._vhsId = "vhs_scene_detect_btn";
        btnSync.serialize = false;
    }

    let btnSplit = getWidget(node, "vhs_split_btn");
    if (!btnSplit) {
        btnSplit = node.addWidget("button", "⚡ Dividir texto por # entre escenas", null, () => {
            const store = readPromptStore(node);
            const first = store.prompts[0] || "";
            if (first.includes("#")) {
                const parts = first.split("#").map((p) => p.trim()).filter(Boolean);
                if (!parts.length) return;
                const sceneCount = getScheduleItems(node).length;
                const newPrompts = Array.from({ length: sceneCount }, (_, i) => parts[i % parts.length]);
                writePromptStore(node, newPrompts, sceneCount);
                syncPromptWidgets(node, true);
            }
        });
        btnSplit._vhsId = "vhs_split_btn";
        btnSplit.serialize = false;
    }

    let btnClear = getWidget(node, "vhs_clear_prompts_btn");
    if (!btnClear) {
        btnClear = node.addWidget("button", "🗑️ Borrar todos los prompts", null, () => {
            const sceneCount = getScheduleItems(node).length;
            writePromptStore(node, Array.from({ length: sceneCount }, () => ""), sceneCount);
            node._vhsPromptPage = 0;
            node._vhsShowAllPrompts = false;
            syncPromptWidgets(node, true);
        });
        btnClear._vhsId = "vhs_clear_prompts_btn";
        btnClear.serialize = false;
    }
}

function getScheduleItems(node) {
    const plan = node._vhsScenePlan;
    const mode = getWidgetValue(node, "prompt_mode", "per_scene");
    if (plan?.ok) {
        if (mode === "per_batch" && Array.isArray(plan.batches) && plan.batches.length > 0) {
            return plan.batches.map((b, idx) => ({
                label: `Batch #${idx + 1} (Esc.${b.scene_index}${b.blocks_in_scene > 1 ? ` ${b.block_index}/${b.blocks_in_scene}` : ""})`,
                placeholder: `Batch #${idx + 1} • Escena ${b.scene_index} (${b.block_index}/${b.blocks_in_scene}) • frames ${b.start_frame}–${b.end_frame - 1} (${b.frame_count}f | ${b.start_sec}s–${b.end_sec}s) [ov←${b.prev_overlap} ov→${b.next_overlap}]`,
            }));
        }
        if (Array.isArray(plan.scenes) && plan.scenes.length > 0) {
            return plan.scenes.map((s, idx) => ({
                label: `Escena #${idx + 1}${s.num_blocks > 1 ? ` (${s.num_blocks} bloques)` : ""}`,
                placeholder: `Escena #${idx + 1} • frames ${s.start_frame}–${s.end_frame - 1} (${s.frame_count}f | ${s.start_sec}s–${s.end_sec}s) • ${s.num_blocks} ${s.num_blocks > 1 ? "bloques (ov:" + plan.long_scene_overlap + ")" : "inferencia (ov:0)"}`,
            }));
        }
    }
    return [{ label: "Escena #1", placeholder: "Prompt Escena #1" }];
}

function removeWidgetCleanly(node, widget) {
    if (!widget || !node.widgets) return;
    try {
        if (typeof widget.onRemove === "function") widget.onRemove();
    } catch (_) {}
    if (widget.inputEl && widget.inputEl.parentNode) {
        widget.inputEl.parentNode.removeChild(widget.inputEl);
    }
    const idx = node.widgets.indexOf(widget);
    if (idx >= 0) node.widgets.splice(idx, 1);
}

function createDynamicPromptWidget(node, index0, initialText) {
    const name = `${DYNAMIC_PREFIX}${index0 + 1}`;
    const created = ComfyWidgets["STRING"](
        node,
        name,
        ["STRING", { multiline: true, default: initialText || "" }],
        app
    );
    const w = created.widget;
    w.serialize = false;
    w.value = initialText || "";
    if (w.inputEl) {
        w.inputEl.value = initialText || "";
        w.inputEl.rows = 3;
        w.inputEl.style.fontSize = "12px";
        w.inputEl.addEventListener("input", () => {
            w.value = w.inputEl.value;
            const store = readPromptStore(node);
            const copy = [...store.prompts];
            copy[index0] = w.value;
            writePromptStore(node, copy, store.active_count);
        });
    }
    const origCb = w.callback;
    w.callback = function (val) {
        const store = readPromptStore(node);
        const copy = [...store.prompts];
        copy[index0] = val ?? "";
        writePromptStore(node, copy, store.active_count);
        if (origCb) origCb.apply(this, arguments);
    };
    return w;
}

function syncPromptWidgets(node, forceReloadValues = false) {
    if (!node || !node.widgets) return;
    ensureControlWidgets(node);
    updateSummaryText(node);

    const items = getScheduleItems(node);
    const scheduleKey = JSON.stringify(items.map(({ label, placeholder }) => [label, placeholder]));
    if (node._vhsPromptScheduleKey !== scheduleKey) {
        for (const widget of node.widgets.filter((w) => w.name?.startsWith(DYNAMIC_PREFIX))) {
            removeWidgetCleanly(node, widget);
        }
        node._vhsPromptScheduleKey = scheduleKey;
    }
    const store = readPromptStore(node);
    const prompts = [...store.prompts];
    const targetCount = Math.min(MAX_UI_PROMPTS, Math.max(1, items.length));

    while (prompts.length < targetCount) prompts.push("");
    writePromptStore(node, prompts, targetCount);

    const showAll = node._vhsShowAllPrompts === true || targetCount <= 35;
    const pageSize = DEFAULT_PAGE_SIZE;
    const totalPages = Math.ceil(targetCount / pageSize);
    if (node._vhsPromptPage === undefined || node._vhsPromptPage < 0) node._vhsPromptPage = 0;
    if (node._vhsPromptPage >= totalPages) node._vhsPromptPage = Math.max(0, totalPages - 1);

    let startIdx = 0;
    let endIdx = targetCount;

    if (!showAll) {
        startIdx = node._vhsPromptPage * pageSize;
        endIdx = Math.min(targetCount, startIdx + pageSize);

        let navWidget = getWidget(node, "vhs_page_nav");
        if (!navWidget) {
            navWidget = {
                name: "vhs_page_nav",
                type: "vhs_page_nav",
                serialize: false,
                computeSize(width) {
                    return [width, 28];
                },
                draw(ctx, targetNode, widgetWidth, y, widgetHeight) {
                    const margin = 12;
                    const w = widgetWidth - margin * 2;
                    const h = widgetHeight || 24;
                    ctx.save();
                    ctx.fillStyle = "rgba(40, 50, 65, 0.7)";
                    ctx.strokeStyle = "rgba(120, 150, 180, 0.4)";
                    ctx.lineWidth = 1;
                    ctx.beginPath();
                    if (ctx.roundRect) ctx.roundRect(margin, y, w, h, 4);
                    else ctx.rect(margin, y, w, h);
                    ctx.fill();
                    ctx.stroke();
                    ctx.fillStyle = "#f1f5f9";
                    ctx.font = "11px sans-serif";
                    ctx.textAlign = "center";
                    ctx.textBaseline = "middle";
                    ctx.fillText(`Página ${node._vhsPromptPage + 1}/${totalPages} (${startIdx + 1}–${endIdx} de ${targetCount})`, margin + w / 2, y + h / 2);
                    ctx.restore();
                },
            };
            const btnIdx = node.widgets.indexOf(getWidget(node, "vhs_split_btn"));
            node.widgets.splice(btnIdx + 1, 0, navWidget);
        }

        if (!getWidget(node, "vhs_prev_page_btn")) {
            const b = node.addWidget("button", "◀ Página Anterior", null, () => {
                if (node._vhsPromptPage > 0) {
                    node._vhsPromptPage--;
                    syncPromptWidgets(node, true);
                }
            });
            b._vhsId = "vhs_prev_page_btn";
            b.serialize = false;
        }
        if (!getWidget(node, "vhs_next_page_btn")) {
            const b = node.addWidget("button", "Página Siguiente ▶", null, () => {
                if (node._vhsPromptPage < totalPages - 1) {
                    node._vhsPromptPage++;
                    syncPromptWidgets(node, true);
                }
            });
            b._vhsId = "vhs_next_page_btn";
            b.serialize = false;
        }
        if (!getWidget(node, "vhs_show_all_btn")) {
            const b = node.addWidget("button", `👁️ Mostrar Todos (${targetCount})`, null, () => {
                node._vhsShowAllPrompts = true;
                syncPromptWidgets(node, true);
            });
            b._vhsId = "vhs_show_all_btn";
            b.serialize = false;
        }
    } else {
        removeWidgetCleanly(node, getWidget(node, "vhs_page_nav"));
        removeWidgetCleanly(node, getWidget(node, "vhs_prev_page_btn"));
        removeWidgetCleanly(node, getWidget(node, "vhs_next_page_btn"));
        removeWidgetCleanly(node, getWidget(node, "vhs_show_all_btn"));
        if (targetCount > 35 && !getWidget(node, "vhs_paginate_btn")) {
            const b = node.addWidget("button", "📄 Cambiar a Vista Paginada", null, () => {
                node._vhsShowAllPrompts = false;
                syncPromptWidgets(node, true);
            });
            b._vhsId = "vhs_paginate_btn";
            b.serialize = false;
        }
    }

    const currentVisibleCount = endIdx - startIdx;
    const existingDynamic = node.widgets.filter((w) => w.name && w.name.startsWith(DYNAMIC_PREFIX));
    const oldCount = existingDynamic.length;

    for (let i = oldCount - 1; i >= currentVisibleCount; i--) {
        removeWidgetCleanly(node, existingDynamic[i]);
    }

    for (let i = 0; i < Math.min(oldCount, currentVisibleCount); i++) {
        const idx = startIdx + i;
        const w = existingDynamic[i];
        w.name = `${DYNAMIC_PREFIX}${idx + 1}`;
        w.label = items[idx]?.label || `Escena #${idx + 1}`;
        w.value = prompts[idx] || "";
        if (w.inputEl) {
            if (forceReloadValues || w.inputEl.value !== w.value) {
                w.inputEl.value = w.value;
            }
            w.inputEl.placeholder = items[idx]?.placeholder || w.label;
        }
        w.callback = function (val) {
            const st = readPromptStore(node);
            const copy = [...st.prompts];
            copy[idx] = val ?? "";
            writePromptStore(node, copy, st.active_count);
        };
    }

    for (let i = oldCount; i < currentVisibleCount; i++) {
        const idx = startIdx + i;
        const w = createDynamicPromptWidget(node, idx, prompts[idx] || "");
        w.label = items[idx]?.label || `Escena #${idx + 1}`;
        if (w.inputEl) {
            w.inputEl.placeholder = items[idx]?.placeholder || w.label;
        }
    }

    const computed = node.computeSize();
    const newW = Math.max(node.size?.[0] || 520, computed[0], 520);
    const newH = Math.max(computed[1], 360);
    node.setSize([newW, newH]);
    app.graph?.setDirtyCanvas(true, true);
}

async function syncFromSceneLoader(node, forceRefresh = false) {
    if (!node || !node.graph) return;
    if (!getWidgetValue(node, "auto_sync_from_vhs", true) && !forceRefresh) return;

    const { loader } = findSceneNodes(node);
    if (!loader || loader.type !== LOADER_NAME) return;

    const maxFpb = resolveIntInput(loader, "max_frames_per_batch", 145);
    const longOv = resolveIntInput(loader, "long_scene_overlap", 22);
    const scOv = resolveIntInput(loader, "scene_overlap", 0);
    const detector = String(getWidgetValue(loader, "detector", "Adaptive"));
    const adaptiveThr = parseFloat(getWidgetValue(loader, "adaptive_threshold", 3.0)) || 3.0;
    const contentThr = parseFloat(getWidgetValue(loader, "content_threshold", 27.0)) || 27.0;
    const minSceneLen = parseInt(getWidgetValue(loader, "min_scene_len", 15), 10) || 15;
    const forceRate = parseFloat(getWidgetValue(loader, "force_rate", 0)) || 0;
    const frameCap = parseInt(getWidgetValue(loader, "frame_load_cap", 0), 10) || 0;
    const startTime = parseFloat(getWidgetValue(loader, "start_time", 0)) || 0;

    let dirtyUI = false;
    if (setWidgetValue(node, "max_frames_per_batch", maxFpb)) dirtyUI = true;
    if (setWidgetValue(node, "long_scene_overlap", longOv)) dirtyUI = true;
    if (setWidgetValue(node, "scene_overlap", scOv)) dirtyUI = true;
    if (setWidgetValue(node, "detector", detector)) dirtyUI = true;
    if (setWidgetValue(node, "adaptive_threshold", adaptiveThr)) dirtyUI = true;
    if (setWidgetValue(node, "content_threshold", contentThr)) dirtyUI = true;
    if (setWidgetValue(node, "min_scene_len", minSceneLen)) dirtyUI = true;

    const videoWidget = getWidget(loader, "video");
    const rawVideo = (videoWidget?.inputEl && videoWidget.inputEl.value !== undefined)
        ? videoWidget.inputEl.value
        : (videoWidget?.value ?? "");
    const video = String(rawVideo || "").trim().replace(/^["']|["']$/g, "");

    const sig = `${video}|${maxFpb}|${longOv}|${scOv}|${detector}|${adaptiveThr}|${contentThr}|${minSceneLen}|${forceRate}|${frameCap}|${startTime}`;
    if (video && (forceRefresh || sig !== node._vhsLastSceneSig)) {
        node._vhsLastSceneSig = sig;
        const seq = (node._vhsDetectSeq || 0) + 1;
        node._vhsDetectSeq = seq;
        node._vhsSceneDetecting = true;
        updateSummaryText(node);

        try {
            const resp = await api.fetchApi("/vhs_scene_batch/detect", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    video,
                    max_frames_per_batch: maxFpb,
                    long_scene_overlap: longOv,
                    scene_overlap: scOv,
                    detector,
                    adaptive_threshold: adaptiveThr,
                    content_threshold: contentThr,
                    min_scene_len: minSceneLen,
                    force_rate: forceRate,
                    frame_load_cap: frameCap,
                    start_time: startTime,
                    force_refresh: forceRefresh,
                }),
            });
            const data = await resp.json();
            if (seq !== node._vhsDetectSeq) return;
            node._vhsSceneDetecting = false;
            if (data?.ok) {
                node._vhsScenePlan = data;
                if (data.loaded_fps > 0) setWidgetValue(node, "fps", Number(data.loaded_fps.toFixed(3)));
                if (data.loaded_frame_count > 0) setWidgetValue(node, "total_frames", parseInt(data.loaded_frame_count, 10));
                dirtyUI = true;
            }
        } catch (_) {
            node._vhsSceneDetecting = false;
        }
    }

    if (dirtyUI) {
        syncPromptWidgets(node, false);
    }
}

app.registerExtension({
    name: "VHS.SceneBatchPromptDirector",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) return;

        const origOnDrawForeground = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function (ctx) {
            if (origOnDrawForeground) origOnDrawForeground.apply(this, arguments);
            if (this.flags?.collapsed) return;

            const text = this._vhsSummaryText || "Detectando escenas...";
            const margin = 12;
            const y = 32;
            const w = this.size[0] - margin * 2;
            const h = 26;

            ctx.save();
            ctx.fillStyle = "rgba(15, 35, 30, 0.92)";
            ctx.strokeStyle = "rgba(52, 211, 153, 0.8)";
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            if (ctx.roundRect) ctx.roundRect(margin, y, w, h, 6);
            else ctx.rect(margin, y, w, h);
            ctx.fill();
            ctx.stroke();

            ctx.fillStyle = "#34d399";
            ctx.font = "bold 11px monospace";
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(text, margin + 8, y + h / 2, w - 16);
            ctx.restore();
        };

        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
            this.widgets_start_y = 66;
            hideWidget(getWidget(this, "prompts_json"));
            normalizePromptDirectorWidgets(this);

            const triggerParams = [
                "max_frames_per_batch",
                "long_scene_overlap",
                "scene_overlap",
                "detector",
                "adaptive_threshold",
                "content_threshold",
                "min_scene_len",
                "prompt_mode",
                "auto_sync_from_vhs",
            ];
            for (const name of triggerParams) {
                const w = getWidget(this, name);
                if (!w) continue;
                const origCb = w.callback;
                w.callback = (...args) => {
                    const res = origCb ? origCb.apply(w, args) : undefined;
                    if (name === "prompt_mode") {
                        syncPromptWidgets(this, true);
                    } else {
                        this._vhsLastSceneSig = null;
                        syncFromSceneLoader(this, false);
                    }
                    return res;
                };
            }

            setTimeout(() => {
                syncPromptWidgets(this, true);
                syncFromSceneLoader(this, false);
            }, 80);

            if (!this._vhsPollTimer) {
                this._vhsPollTimer = setInterval(() => {
                    syncFromSceneLoader(this, false);
                }, 800);
            }
            return r;
        };

        const origOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const r = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
            this.widgets_start_y = 66;
            if (info?.properties?.prompts_store) {
                this.properties = this.properties || {};
                this.properties.prompts_store = info.properties.prompts_store;
            }
            hideWidget(getWidget(this, "prompts_json"));
            normalizePromptDirectorWidgets(this);
            this._vhsLastSceneSig = null;
            setTimeout(() => {
                syncPromptWidgets(this, true);
                syncFromSceneLoader(this, false);
            }, 100);
            return r;
        };

        const origOnRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            if (this._vhsPollTimer) {
                clearInterval(this._vhsPollTimer);
                this._vhsPollTimer = null;
            }
            if (this.widgets) {
                const dynamic = this.widgets.filter((w) => w.name && w.name.startsWith(DYNAMIC_PREFIX));
                for (const w of dynamic) removeWidgetCleanly(this, w);
            }
            return origOnRemoved ? origOnRemoved.apply(this, arguments) : undefined;
        };
    },
});
