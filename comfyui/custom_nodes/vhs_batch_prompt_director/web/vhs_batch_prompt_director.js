import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";
import { api } from "../../scripts/api.js";

const NODE_NAME = "VHSBatchPromptDirector";
const MAX_UI_PROMPTS = 2000;
const DYNAMIC_PREFIX = "prompt_";
const DEFAULT_PAGE_SIZE = 25;

function getWidget(node, name) {
    return node?.widgets?.find((w) => w.name === name);
}

function getWidgetValue(node, name, fallback = undefined) {
    const w = getWidget(node, name);
    return w !== undefined ? w.value : fallback;
}

function normalizePromptModes(node) {
    const modes = [
        ["on_overflow", ["hold_last", "loop"], "hold_last"],
        ["on_empty_prompt", ["reuse_previous", "allow_empty"], "reuse_previous"],
    ];
    let changed = false;
    for (const [name, allowed, fallback] of modes) {
        const widget = getWidget(node, name);
        if (widget && !allowed.includes(widget.value)) {
            widget.value = fallback;
            changed = true;
        }
    }
    if (changed) app.graph?.setDirtyCanvas?.(true, true);
}

function setWidgetValue(node, name, value) {
    const w = getWidget(node, name);
    if (!w) return false;
    if (w.value === value) return false;
    w.value = value;
    return true;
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

function readPromptStore(node) {
    if (!node) return { prompts: [""], active_count: 1 };

    // 1. Try node.properties.prompts_store (bulletproof across workflow saves)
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

    // 2. Try prompts_json widget
    const w = getWidget(node, "prompts_json");
    if (w && w.value) {
        try {
            const parsed = typeof w.value === "string" ? JSON.parse(w.value) : w.value;
            if (Array.isArray(parsed) && parsed.length > 0) {
                return {
                    prompts: parsed.map((x) => String(x ?? "")),
                    active_count: parsed.length,
                };
            }
            if (parsed && typeof parsed === "object" && Array.isArray(parsed.prompts) && parsed.prompts.length > 0) {
                return {
                    prompts: parsed.prompts.map((x) => String(x ?? "")),
                    active_count: Math.max(1, parseInt(parsed.active_count ?? parsed.prompts.length, 10) || parsed.prompts.length),
                };
            }
        } catch (_) {}
    }

    // 3. Fallback to whatever propStore had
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

    // Save to node.properties (immune to widget index shifts)
    node.properties = node.properties || {};
    node.properties.prompts_store = {
        prompts: cleanPrompts,
        active_count: count,
    };

    // Save to prompts_json widget
    const w = getWidget(node, "prompts_json");
    if (w) {
        w.value = JSON.stringify({
            prompts: cleanPrompts,
            active_count: count,
        });
    }
}

function computeExpectedBatches(node) {
    const fpb = Math.max(1, parseInt(getWidgetValue(node, "frames_per_batch", 121), 10) || 121);
    const overlap = Math.max(0, Math.min(fpb - 1, parseInt(getWidgetValue(node, "overlap", 22), 10) || 0));
    const fps = Math.max(0.01, parseFloat(getWidgetValue(node, "fps", 24.0)) || 24.0);
    const dur = Math.max(0, parseFloat(getWidgetValue(node, "duration_sec", 10.0)) || 0);
    const totalFramesInput = Math.max(0, parseInt(getWidgetValue(node, "total_frames", 0), 10) || 0);

    const effFrames = totalFramesInput > 0
        ? totalFramesInput
        : Math.max(1, Math.round(dur * fps));

    const stride = Math.max(1, fpb - overlap);
    const totalBatches = effFrames <= fpb ? 1 : Math.max(1, Math.ceil((effFrames - overlap) / stride));
    return { fpb, overlap, stride, fps, dur, effFrames, totalBatches };
}

function updateSummaryText(node) {
    const { fpb, overlap, fps, effFrames, totalBatches } = computeExpectedBatches(node);
    const realDur = fps > 0 ? (effFrames / fps).toFixed(2) : "0.00";
    node._vhsSummaryText = `🎬 ${effFrames} frames @ ${fps.toFixed(2)}fps (${realDur}s) | ${fpb}f/batch (ov:${overlap}) → ${totalBatches} BATCHES`;
    app.graph?.setDirtyCanvas(true, false);
}

function ensureControlWidgets(node) {
    // Buttons are added cleanly at the end without shifting Python widget indices
    let btnSync = getWidget(node, "vhs_sync_btn");
    if (!btnSync) {
        btnSync = node.addWidget("button", "🔄 Sincronizar Video y Batches", null, () => {
            node._vhsLastProbeSig = null;
            syncFromVHS(node);
        });
        btnSync.serialize = false;
    }

    let btnSplit = getWidget(node, "vhs_split_btn");
    if (!btnSplit) {
        btnSplit = node.addWidget("button", "⚡ Dividir texto por # entre batches", null, () => {
            const store = readPromptStore(node);
            const first = store.prompts[0] || "";
            if (first.includes("#")) {
                const parts = first.split("#").map((p) => p.trim()).filter(Boolean);
                const newPrompts = [...store.prompts];
                for (let i = 0; i < parts.length; i++) {
                    newPrompts[i] = parts[i];
                }
                writePromptStore(node, newPrompts, Math.max(newPrompts.length, parts.length));
                syncPromptWidgets(node, true);
            }
        });
        btnSplit.serialize = false;
    }
}

function formatRangePlaceholder(index0, fpb, overlap, fps, effFrames) {
    const stride = Math.max(1, fpb - overlap);
    const startF = index0 * stride;
    const endF = Math.min(effFrames - 1, startF + fpb - 1);
    const startT = fps > 0 ? (startF / fps).toFixed(2) : "0.00";
    const endT = fps > 0 ? (Math.max(startF, endF) / fps).toFixed(2) : "0.00";
    return `Prompt Batch #${index0 + 1} • frames ${startF}–${Math.max(startF, endF)} (${startT}s–${endT}s)`;
}

function removeWidgetCleanly(node, widget) {
    if (!widget || !node.widgets) return;
    try {
        if (typeof widget.onRemove === "function") {
            widget.onRemove();
        }
    } catch (_) {}
    if (widget.inputEl && widget.inputEl.parentNode) {
        widget.inputEl.parentNode.removeChild(widget.inputEl);
    }
    const idx = node.widgets.indexOf(widget);
    if (idx >= 0) {
        node.widgets.splice(idx, 1);
    }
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

    const { fpb, overlap, fps, effFrames, totalBatches } = computeExpectedBatches(node);
    const store = readPromptStore(node);
    const prompts = [...store.prompts];

    // targetCount is strictly the number of batches required for the loaded video
    const targetCount = Math.min(MAX_UI_PROMPTS, Math.max(1, totalBatches));

    // Pad only if we need more slots, NEVER truncate existing prompts!
    while (prompts.length < targetCount) {
        prompts.push("");
    }
    writePromptStore(node, prompts, targetCount);

    const showAll = node._vhsShowAllPrompts === true || targetCount <= 35;
    const pageSize = DEFAULT_PAGE_SIZE;
    const totalPages = Math.ceil(targetCount / pageSize);
    if (node._vhsPromptPage === undefined || node._vhsPromptPage < 0) {
        node._vhsPromptPage = 0;
    }
    if (node._vhsPromptPage >= totalPages) {
        node._vhsPromptPage = Math.max(0, totalPages - 1);
    }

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
                    const pageText = `Página ${node._vhsPromptPage + 1}/${totalPages} (Batches ${startIdx + 1}–${endIdx} de ${targetCount})`;
                    ctx.fillText(pageText, margin + w / 2, y + h / 2);
                    ctx.restore();
                },
            };
            const btnIdx = node.widgets.indexOf(getWidget(node, "vhs_split_btn"));
            node.widgets.splice(btnIdx + 1, 0, navWidget);
        }

        let btnPrev = getWidget(node, "vhs_prev_page_btn");
        if (!btnPrev) {
            btnPrev = node.addWidget("button", "◀ Página Anterior", null, () => {
                if (node._vhsPromptPage > 0) {
                    node._vhsPromptPage--;
                    syncPromptWidgets(node, true);
                }
            });
            btnPrev.serialize = false;
        }

        let btnNext = getWidget(node, "vhs_next_page_btn");
        if (!btnNext) {
            btnNext = node.addWidget("button", "Página Siguiente ▶", null, () => {
                if (node._vhsPromptPage < totalPages - 1) {
                    node._vhsPromptPage++;
                    syncPromptWidgets(node, true);
                }
            });
            btnNext.serialize = false;
        }

        let btnShowAll = getWidget(node, "vhs_show_all_btn");
        if (!btnShowAll) {
            btnShowAll = node.addWidget("button", `👁️ Mostrar Todos (${targetCount} batches)`, null, () => {
                node._vhsShowAllPrompts = true;
                syncPromptWidgets(node, true);
            });
            btnShowAll.serialize = false;
        }
    } else {
        removeWidgetCleanly(node, getWidget(node, "vhs_page_nav"));
        removeWidgetCleanly(node, getWidget(node, "vhs_prev_page_btn"));
        removeWidgetCleanly(node, getWidget(node, "vhs_next_page_btn"));

        if (targetCount > 35) {
            let btnPaginate = getWidget(node, "vhs_paginate_btn");
            if (!btnPaginate) {
                btnPaginate = node.addWidget("button", "📄 Cambiar a Vista Paginada", null, () => {
                    node._vhsShowAllPrompts = false;
                    syncPromptWidgets(node, true);
                });
                btnPaginate.serialize = false;
            }
        }
    }

    const currentVisibleCount = endIdx - startIdx;
    const existingDynamic = node.widgets.filter((w) =>
        w.name && w.name.startsWith(DYNAMIC_PREFIX)
    );
    const oldCount = existingDynamic.length;

    // Eliminar sobrantes
    for (let i = oldCount - 1; i >= currentVisibleCount; i--) {
        removeWidgetCleanly(node, existingDynamic[i]);
    }

    // Actualizar existentes
    for (let i = 0; i < Math.min(oldCount, currentVisibleCount); i++) {
        const batchIndex = startIdx + i;
        const w = existingDynamic[i];
        w.name = `${DYNAMIC_PREFIX}${batchIndex + 1}`;
        w.label = `Prompt Batch #${batchIndex + 1}`;
        w.value = prompts[batchIndex] || "";
        if (w.inputEl) {
            w.inputEl.value = w.value;
            w.inputEl.placeholder = formatRangePlaceholder(batchIndex, fpb, overlap, fps, effFrames);
        }
        w.callback = function (val) {
            const st = readPromptStore(node);
            const copy = [...st.prompts];
            copy[batchIndex] = val ?? "";
            writePromptStore(node, copy, st.active_count);
        };
    }

    // Agregar faltantes
    for (let i = oldCount; i < currentVisibleCount; i++) {
        const batchIndex = startIdx + i;
        const w = createDynamicPromptWidget(node, batchIndex, prompts[batchIndex] || "");
        w.label = `Prompt Batch #${batchIndex + 1}`;
        if (w.inputEl) {
            w.inputEl.placeholder = formatRangePlaceholder(batchIndex, fpb, overlap, fps, effFrames);
        }
    }

    const computed = node.computeSize();
    const newW = Math.max(node.size?.[0] || 500, computed[0], 500);
    const newH = Math.max(computed[1], 320);
    node.setSize([newW, newH]);

    app.graph?.setDirtyCanvas(true, true);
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

function findVHSNodes(node) {
    const graph = node?.graph || app.graph;
    const batchManager = getUpstreamNode(node, "meta_batch");
    let loader = getUpstreamNode(node, "video_info");

    if (loader && loader.type === "VHS_VideoInfo") {
        loader = getUpstreamNode(loader, "video_info") || loader;
    }

    if (!loader && batchManager && graph) {
        const out = batchManager.outputs?.[0];
        if (out?.links?.length) {
            for (const linkId of out.links) {
                const link = graph.links?.[linkId];
                if (!link) continue;
                const target = graph.getNodeById(link.target_id);
                if (target && String(target.type || "").startsWith("VHS_LoadVideo")) {
                    loader = target;
                    break;
                }
            }
        }
    }

    return { batchManager, loader };
}

async function syncFromVHS(node) {
    if (!node || !node.graph) return;
    if (!getWidgetValue(node, "auto_sync_from_vhs", true)) return;

    const { batchManager, loader } = findVHSNodes(node);
    let dirtyUI = false;

    if (batchManager) {
        let fpb = parseInt(getWidgetValue(batchManager, "frames_per_batch", 0), 10);
        const fpbUpstream = getUpstreamNode(batchManager, "frames_per_batch");
        if (fpbUpstream) {
            const val = parseInt(getWidgetValue(fpbUpstream, "value", fpb), 10);
            if (val > 0) fpb = val;
        }
        if (fpb > 0 && setWidgetValue(node, "frames_per_batch", fpb)) {
            dirtyUI = true;
        }

        let overlap = parseInt(getWidgetValue(batchManager, "overlap", 0), 10);
        const overlapUpstream = getUpstreamNode(batchManager, "overlap");
        if (overlapUpstream) {
            const val = parseInt(getWidgetValue(overlapUpstream, "value", overlap), 10);
            if (!isNaN(val)) overlap = val;
        }
        if (!isNaN(overlap) && setWidgetValue(node, "overlap", overlap)) {
            dirtyUI = true;
        }
    }

    if (loader) {
        const videoWidget = getWidget(loader, "video");
        const rawVideo = (videoWidget?.inputEl && videoWidget.inputEl.value !== undefined)
            ? videoWidget.inputEl.value
            : (videoWidget?.value ?? "");
        const video = String(rawVideo || "").trim().replace(/^["']|["']$/g, "");

        if (videoWidget && !videoWidget._directorHooked) {
            videoWidget._directorHooked = true;
            const origCb = videoWidget.callback;
            videoWidget.callback = function () {
                const r = origCb ? origCb.apply(this, arguments) : undefined;
                setTimeout(() => {
                    node._vhsLastProbeSig = null;
                    syncFromVHS(node);
                }, 10);
                return r;
            };
            if (videoWidget.inputEl) {
                videoWidget.inputEl.addEventListener("input", () => {
                    setTimeout(() => {
                        node._vhsLastProbeSig = null;
                        syncFromVHS(node);
                    }, 50);
                });
                videoWidget.inputEl.addEventListener("change", () => {
                    setTimeout(() => {
                        node._vhsLastProbeSig = null;
                        syncFromVHS(node);
                    }, 10);
                });
            }
        }

        const forceRate = parseFloat(getWidgetValue(loader, "force_rate", 0)) || 0;
        const frameLoadCap = parseInt(getWidgetValue(loader, "frame_load_cap", 0), 10) || 0;
        const skipFirst = parseInt(getWidgetValue(loader, "skip_first_frames", 0), 10) || 0;
        const selectNth = parseInt(getWidgetValue(loader, "select_every_nth", 1), 10) || 1;

        const sig = `${video}|${forceRate}|${frameLoadCap}|${skipFirst}|${selectNth}`;
        if (video && sig !== node._vhsLastProbeSig) {
            node._vhsLastProbeSig = sig;
            const seq = (node._vhsProbeSeq || 0) + 1;
            node._vhsProbeSeq = seq;

            try {
                const resp = await api.fetchApi("/vhs_batch_prompts/probe", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        video,
                        force_rate: forceRate,
                        frame_load_cap: frameLoadCap,
                        skip_first_frames: skipFirst,
                        select_every_nth: selectNth,
                    }),
                });
                const data = await resp.json();
                if (seq !== node._vhsProbeSeq) return;

                if (data?.ok) {
                    if (data.loaded_fps > 0) {
                        setWidgetValue(node, "fps", Number(data.loaded_fps.toFixed(3)));
                    }
                    if (data.loaded_duration >= 0) {
                        setWidgetValue(node, "duration_sec", Number(data.loaded_duration.toFixed(3)));
                    }
                    if (data.loaded_frame_count > 0) {
                        setWidgetValue(node, "total_frames", parseInt(data.loaded_frame_count, 10));
                    }
                    dirtyUI = true;
                }
            } catch (_) {}
        }
    }

    if (dirtyUI) {
        syncPromptWidgets(node, false);
    }
}

app.registerExtension({
    name: "VHS.BatchPromptDirector",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) return;

        // Custom Foreground drawing for the top summary banner (zero widget interference)
        const origOnDrawForeground = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function (ctx) {
            if (origOnDrawForeground) origOnDrawForeground.apply(this, arguments);
            if (this.flags?.collapsed) return;

            const text = this._vhsSummaryText || "Calculando batches...";
            const margin = 12;
            const y = 32;
            const w = this.size[0] - margin * 2;
            const h = 26;

            ctx.save();
            ctx.fillStyle = "rgba(15, 30, 50, 0.92)";
            ctx.strokeStyle = "rgba(56, 189, 248, 0.75)";
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            if (ctx.roundRect) ctx.roundRect(margin, y, w, h, 6);
            else ctx.rect(margin, y, w, h);
            ctx.fill();
            ctx.stroke();

            ctx.fillStyle = "#38bdf8";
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

            const triggerParams = [
                "frames_per_batch",
                "overlap",
                "fps",
                "duration_sec",
                "total_frames",
                "auto_sync_from_vhs",
            ];
            for (const name of triggerParams) {
                const w = getWidget(this, name);
                if (!w) continue;
                const origCb = w.callback;
                w.callback = (...args) => {
                    const res = origCb ? origCb.apply(w, args) : undefined;
                    if (name === "auto_sync_from_vhs" && w.value) {
                        this._vhsLastProbeSig = null;
                        syncFromVHS(this);
                    } else {
                        syncPromptWidgets(this, false);
                    }
                    return res;
                };
            }

            setTimeout(() => {
                syncPromptWidgets(this, true);
                syncFromVHS(this);
            }, 60);

            if (!this._vhsPollTimer) {
                this._vhsPollTimer = setInterval(() => {
                    syncFromVHS(this);
                }, 500);
            }

            return r;
        };

        const origOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const r = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
            this.widgets_start_y = 66;

            // Restore from info.properties or info.widgets_values
            if (info?.properties?.prompts_store) {
                this.properties = this.properties || {};
                this.properties.prompts_store = info.properties.prompts_store;
            }

            normalizePromptModes(this);
            hideWidget(getWidget(this, "prompts_json"));
            this._vhsLastProbeSig = null;
            setTimeout(() => {
                normalizePromptModes(this);
                syncPromptWidgets(this, true);
                syncFromVHS(this);
            }, 80);
            return r;
        };

        const origOnConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const r = origOnConnectionsChange
                ? origOnConnectionsChange.apply(this, arguments)
                : undefined;
            this._vhsLastProbeSig = null;
            setTimeout(() => syncFromVHS(this), 50);
            return r;
        };

        const origOnRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            if (this._vhsPollTimer) {
                clearInterval(this._vhsPollTimer);
                this._vhsPollTimer = null;
            }
            if (this.widgets) {
                const dynamic = this.widgets.filter((w) =>
                    w.name && w.name.startsWith(DYNAMIC_PREFIX)
                );
                for (const w of dynamic) {
                    removeWidgetCleanly(this, w);
                }
            }
            return origOnRemoved ? origOnRemoved.apply(this, arguments) : undefined;
        };
    },
});
