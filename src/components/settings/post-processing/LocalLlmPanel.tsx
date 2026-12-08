import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Check, Download, Play, Plug, Square, Trash2, X } from "lucide-react";
import {
  commands,
  events,
  type LocalLlmConfig,
  type LocalLlmDownloadProgressEvent,
  type LocalLlmMode,
  type LocalLlmModelInfo,
  type LocalLlmRuntimeBackend,
  type LocalLlmStatus,
  type ModelUnloadTimeout,
} from "@/bindings";
import { useSettings } from "@/hooks/useSettings";
import { Dropdown, SettingContainer, ToggleSwitch } from "@/components/ui";
import { Alert } from "../../ui/Alert";
import { Button } from "../../ui/Button";
import { Input } from "../../ui/Input";

const DEFAULT_LOCAL_LLM_CONFIG: Required<LocalLlmConfig> = {
  mode: "managed",
  selected_model_id: "qwen3-4b-q4_k_m",
  custom_model_path: null,
  server_binary_path: null,
  runtime_backend: "auto",
  external_base_url: "http://127.0.0.1:8080/v1",
  external_model: "",
  port: 8178,
  ctx_size: 2048,
  gpu_layers: 99,
  unload_timeout: "min5" as ModelUnloadTimeout,
  request_timeout_secs: 8,
  fallback_provider_id: null,
  low_vram_kv_cache: true,
};

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 MB";
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  const mb = bytes / (1024 * 1024);
  return `${mb.toFixed(0)} MB`;
}

export const LocalLlmPanel: React.FC = React.memo(() => {
  const { t } = useTranslation();
  const { settings, updateSetting, isUpdating } = useSettings();

  const config: Required<LocalLlmConfig> = useMemo(
    () => ({
      ...DEFAULT_LOCAL_LLM_CONFIG,
      ...(settings?.local_llm ?? {}),
    }),
    [settings?.local_llm],
  );

  const [status, setStatus] = useState<LocalLlmStatus | null>(null);
  const [models, setModels] = useState<LocalLlmModelInfo[]>([]);
  const [downloads, setDownloads] = useState<
    Record<string, LocalLlmDownloadProgressEvent>
  >({});
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{
    variant: "info" | "error";
    text: string;
  } | null>(null);

  // Local text drafts so typing doesn't spam backend restarts on every keystroke.
  const [externalUrlDraft, setExternalUrlDraft] = useState(
    config.external_base_url,
  );
  const [externalModelDraft, setExternalModelDraft] = useState(
    config.external_model,
  );
  const [customModelPathDraft, setCustomModelPathDraft] = useState(
    config.custom_model_path ?? "",
  );
  const [serverBinaryPathDraft, setServerBinaryPathDraft] = useState(
    config.server_binary_path ?? "",
  );
  const [portDraft, setPortDraft] = useState(String(config.port));
  const [ctxDraft, setCtxDraft] = useState(String(config.ctx_size));
  const [gpuLayersDraft, setGpuLayersDraft] = useState(
    String(config.gpu_layers),
  );
  const [timeoutDraft, setTimeoutDraft] = useState(
    String(config.request_timeout_secs),
  );

  useEffect(() => {
    setExternalUrlDraft(config.external_base_url);
    setExternalModelDraft(config.external_model);
    setCustomModelPathDraft(config.custom_model_path ?? "");
    setServerBinaryPathDraft(config.server_binary_path ?? "");
    setPortDraft(String(config.port));
    setCtxDraft(String(config.ctx_size));
    setGpuLayersDraft(String(config.gpu_layers));
    setTimeoutDraft(String(config.request_timeout_secs));
  }, [config]);

  const refreshState = useCallback(async () => {
    const [statusRes, modelsRes] = await Promise.all([
      commands.getLocalLlmStatus(),
      commands.getLocalLlmModels(),
    ]);
    if (statusRes.status === "ok") {
      setStatus(statusRes.data);
    }
    if (modelsRes.status === "ok") {
      setModels(modelsRes.data);
    }
  }, []);

  useEffect(() => {
    void refreshState();

    const unlistenStatus = events.localLlmStatusEvent.listen((event) => {
      setStatus(event.payload.status);
    });
    const unlistenProgress = events.localLlmDownloadProgressEvent.listen(
      (event) => {
        const p = event.payload;
        setDownloads((prev) => {
          if (p.done) {
            const next = { ...prev };
            delete next[p.id];
            return next;
          }
          return { ...prev, [p.id]: p };
        });
        if (p.done) {
          if (p.error) {
            setFeedback({ variant: "error", text: p.error });
          }
          void refreshState();
        }
      },
    );

    return () => {
      void unlistenStatus.then((fn) => fn());
      void unlistenProgress.then((fn) => fn());
    };
  }, [refreshState]);

  const patchConfig = useCallback(
    async (patch: Partial<LocalLlmConfig>) => {
      const next: LocalLlmConfig = { ...config, ...patch };
      await updateSetting("local_llm", next);
      await refreshState();
    },
    [config, updateSetting, refreshState],
  );

  const handleStart = async () => {
    setFeedback(null);
    setBusyAction("start");
    try {
      const res = await commands.startLocalLlmServer();
      if (res.status === "ok") {
        setStatus(res.data);
      } else {
        setFeedback({ variant: "error", text: res.error });
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleStop = async () => {
    setFeedback(null);
    setBusyAction("stop");
    try {
      const res = await commands.stopLocalLlmServer();
      if (res.status === "ok") {
        setStatus(res.data);
      } else {
        setFeedback({ variant: "error", text: res.error });
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleTestConnection = async () => {
    setFeedback(null);
    setBusyAction("test");
    try {
      const res = await commands.testLocalLlmConnection();
      if (res.status === "ok") {
        setFeedback({ variant: "info", text: res.data });
      } else {
        setFeedback({ variant: "error", text: res.error });
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleInstallRuntime = async () => {
    setFeedback(null);
    const res = await commands.installLocalLlmRuntime(config.runtime_backend);
    if (res.status === "error") {
      setFeedback({ variant: "error", text: res.error });
    } else {
      setFeedback({
        variant: "info",
        text: t("settings.postProcessing.localLlm.runtimeInstalledAt", {
          path: res.data,
        }),
      });
    }
    await refreshState();
  };

  const handleDownloadModel = async (modelId: string) => {
    setFeedback(null);
    const res = await commands.downloadLocalLlmModel(modelId);
    if (res.status === "error") {
      setFeedback({ variant: "error", text: res.error });
    }
    await refreshState();
  };

  const handleDeleteModel = async (modelId: string) => {
    setFeedback(null);
    const res = await commands.deleteLocalLlmModel(modelId);
    if (res.status === "error") {
      setFeedback({ variant: "error", text: res.error });
    }
    await refreshState();
  };

  const handleCancelDownload = async (id: string) => {
    await commands.cancelLocalLlmDownload(id);
  };

  const fallbackProviderOptions = useMemo(() => {
    const remote = (settings?.post_process_providers ?? [])
      .filter((p) => p.id !== "local_llm")
      .map((p) => ({ value: p.id, label: p.label }));
    return [
      {
        value: "",
        label: t("settings.postProcessing.localLlm.fallbackNone"),
      },
      ...remote,
    ];
  }, [settings?.post_process_providers, t]);

  const unloadOptions = useMemo(
    () => [
      {
        value: "never",
        label: t("settings.advanced.modelUnload.options.never"),
      },
      {
        value: "immediately",
        label: t("settings.advanced.modelUnload.options.immediately"),
      },
      {
        value: "min2",
        label: t("settings.advanced.modelUnload.options.min2"),
      },
      {
        value: "min5",
        label: t("settings.advanced.modelUnload.options.min5"),
      },
      {
        value: "min10",
        label: t("settings.advanced.modelUnload.options.min10"),
      },
      {
        value: "min15",
        label: t("settings.advanced.modelUnload.options.min15"),
      },
      {
        value: "hour1",
        label: t("settings.advanced.modelUnload.options.hour1"),
      },
    ],
    [t],
  );

  const runtimeDownload = downloads["llama_runtime"];
  const serverState = status?.state ?? "stopped";

  const statusDotClass =
    serverState === "ready"
      ? "bg-moss"
      : serverState === "starting"
        ? "bg-warning"
        : serverState === "error"
          ? "bg-error"
          : "bg-ink-3/50";

  const statusLabel =
    serverState === "ready"
      ? t("settings.postProcessing.localLlm.status.ready")
      : serverState === "starting"
        ? t("settings.postProcessing.localLlm.status.starting")
        : serverState === "error"
          ? t("settings.postProcessing.localLlm.status.error")
          : t("settings.postProcessing.localLlm.status.stopped");

  return (
    <>
      <SettingContainer
        title={t("settings.postProcessing.localLlm.mode.title")}
        description={t("settings.postProcessing.localLlm.mode.description")}
        descriptionMode="tooltip"
        layout="horizontal"
        grouped={true}
      >
        <Dropdown
          options={[
            {
              value: "managed",
              label: t("settings.postProcessing.localLlm.mode.managed"),
            },
            {
              value: "external",
              label: t("settings.postProcessing.localLlm.mode.external"),
            },
          ]}
          selectedValue={config.mode}
          onSelect={(v) => void patchConfig({ mode: v as LocalLlmMode })}
          disabled={isUpdating("local_llm")}
        />
      </SettingContainer>

      {/* Live sidecar status bar */}
      <div className="px-4 py-3 border-t border-line space-y-3">
        <div className="flex items-center justify-between gap-3 flex-wrap">
          <div className="flex items-center gap-2.5 min-w-0">
            <span
              className={`h-2 w-2 rounded-full shrink-0 ${statusDotClass}`}
              aria-hidden="true"
            />
            <span className="text-sm font-medium text-text">{statusLabel}</span>
            <span className="text-xs font-mono tabular-nums text-ink-3 truncate">
              {status?.base_url ?? `http://127.0.0.1:${config.port}/v1`}
            </span>
          </div>

          <div className="flex items-center gap-2">
            {config.mode === "managed" && serverState !== "ready" && (
              <Button
                variant="primary"
                size="sm"
                onClick={handleStart}
                disabled={busyAction !== null || serverState === "starting"}
                className="inline-flex items-center gap-1.5"
              >
                <Play className="w-3.5 h-3.5" strokeWidth={1.75} />
                <span>
                  {t("settings.postProcessing.localLlm.actions.start")}
                </span>
              </Button>
            )}
            {config.mode === "managed" &&
              (serverState === "ready" || serverState === "starting") && (
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={handleStop}
                  disabled={busyAction !== null}
                  className="inline-flex items-center gap-1.5"
                >
                  <Square className="w-3.5 h-3.5" strokeWidth={1.75} />
                  <span>
                    {t("settings.postProcessing.localLlm.actions.stop")}
                  </span>
                </Button>
              )}
            <Button
              variant="secondary"
              size="sm"
              onClick={handleTestConnection}
              disabled={busyAction !== null}
              className="inline-flex items-center gap-1.5"
            >
              <Plug className="w-3.5 h-3.5" strokeWidth={1.75} />
              <span>{t("settings.postProcessing.localLlm.actions.test")}</span>
            </Button>
          </div>
        </div>

        {status?.last_error && (
          <Alert variant="error" contained>
            {status.last_error}
          </Alert>
        )}
        {feedback && (
          <Alert variant={feedback.variant} contained>
            {feedback.text}
          </Alert>
        )}
      </div>

      {config.mode === "managed" ? (
        <>
          {/* Runtime installer row */}
          <SettingContainer
            title={t("settings.postProcessing.localLlm.runtime.title")}
            description={t(
              "settings.postProcessing.localLlm.runtime.description",
            )}
            descriptionMode="tooltip"
            layout="stacked"
            grouped={true}
          >
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-2 flex-wrap">
                <div className="text-xs text-ink-3 min-w-0 truncate font-mono">
                  {status?.runtime_installed
                    ? status.runtime_path
                    : t(
                        "settings.postProcessing.localLlm.runtime.notInstalled",
                      )}
                </div>
                <div className="flex items-center gap-2">
                  <Dropdown
                    options={[
                      {
                        value: "auto",
                        label: t(
                          "settings.postProcessing.localLlm.runtime.backends.auto",
                        ),
                      },
                      {
                        value: "cuda",
                        label: t(
                          "settings.postProcessing.localLlm.runtime.backends.cuda",
                        ),
                      },
                      {
                        value: "vulkan",
                        label: t(
                          "settings.postProcessing.localLlm.runtime.backends.vulkan",
                        ),
                      },
                      {
                        value: "cpu",
                        label: t(
                          "settings.postProcessing.localLlm.runtime.backends.cpu",
                        ),
                      },
                    ]}
                    selectedValue={config.runtime_backend}
                    onSelect={(v) =>
                      void patchConfig({
                        runtime_backend: v as LocalLlmRuntimeBackend,
                      })
                    }
                    disabled={!!runtimeDownload}
                  />
                  {runtimeDownload ? (
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => void handleCancelDownload("llama_runtime")}
                      className="inline-flex items-center gap-1"
                    >
                      <X className="w-3.5 h-3.5" strokeWidth={1.75} />
                      <span>{t("settings.postProcessing.prompts.cancel")}</span>
                    </Button>
                  ) : (
                    <Button
                      variant={
                        status?.runtime_installed ? "secondary" : "primary"
                      }
                      size="sm"
                      onClick={() => void handleInstallRuntime()}
                      className="inline-flex items-center gap-1.5"
                    >
                      <Download className="w-3.5 h-3.5" strokeWidth={1.75} />
                      <span>
                        {status?.runtime_installed
                          ? t(
                              "settings.postProcessing.localLlm.runtime.reinstall",
                            )
                          : t(
                              "settings.postProcessing.localLlm.runtime.install",
                            )}
                      </span>
                    </Button>
                  )}
                </div>
              </div>

              {runtimeDownload && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs text-ink-3">
                    <span>{runtimeDownload.stage}</span>
                    <span className="font-mono tabular-nums">
                      {runtimeDownload.percentage.toFixed(0)}%
                    </span>
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-wash overflow-hidden">
                    <div
                      className="h-full bg-logo-primary transition-[width] duration-150"
                      style={{ width: `${runtimeDownload.percentage}%` }}
                    />
                  </div>
                </div>
              )}
            </div>
          </SettingContainer>

          {/* Curated in-app GGUF model catalog */}
          <SettingContainer
            title={t("settings.postProcessing.localLlm.models.title")}
            description={t(
              "settings.postProcessing.localLlm.models.description",
            )}
            descriptionMode="tooltip"
            layout="stacked"
            grouped={true}
          >
            <div className="space-y-2">
              {models.map((model) => {
                const isSelected =
                  !config.custom_model_path &&
                  config.selected_model_id === model.id;
                const progress = downloads[model.id];
                const isDownloading = model.is_downloading || !!progress;

                return (
                  <div
                    key={model.id}
                    className={`rounded-lg border p-3 transition-colors ${
                      isSelected
                        ? "border-logo-primary/50 bg-wash"
                        : "border-line bg-transparent"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-sm font-medium text-text">
                            {model.name}
                          </span>
                          {model.recommended && (
                            <span className="text-xs text-ink-3">
                              {t(
                                "settings.postProcessing.localLlm.models.recommended",
                              )}
                            </span>
                          )}
                        </div>
                        <p className="text-xs text-ink-3 leading-relaxed">
                          {model.description}
                        </p>
                        <div className="text-xs font-mono tabular-nums text-ink-3 pt-0.5">
                          {t(
                            "settings.postProcessing.localLlm.models.sizeAndVram",
                            {
                              size: formatBytes(model.size_bytes),
                              vram: model.vram_gb.toFixed(1),
                            },
                          )}
                        </div>
                      </div>

                      <div className="flex items-center gap-1.5 shrink-0">
                        {isDownloading ? (
                          <Button
                            variant="secondary"
                            size="sm"
                            onClick={() => void handleCancelDownload(model.id)}
                            className="inline-flex items-center gap-1"
                          >
                            <X className="w-3.5 h-3.5" strokeWidth={1.75} />
                            <span>
                              {t("settings.postProcessing.prompts.cancel")}
                            </span>
                          </Button>
                        ) : model.is_downloaded ? (
                          <>
                            <Button
                              variant={isSelected ? "primary" : "secondary"}
                              size="sm"
                              onClick={() =>
                                void patchConfig({
                                  selected_model_id: model.id,
                                  custom_model_path: null,
                                })
                              }
                              className="inline-flex items-center gap-1"
                            >
                              {isSelected && (
                                <Check
                                  className="w-3.5 h-3.5"
                                  strokeWidth={2}
                                />
                              )}
                              <span>
                                {isSelected
                                  ? t(
                                      "settings.postProcessing.localLlm.models.selected",
                                    )
                                  : t(
                                      "settings.postProcessing.localLlm.models.use",
                                    )}
                              </span>
                            </Button>
                            <Button
                              variant="secondary"
                              size="sm"
                              onClick={() => void handleDeleteModel(model.id)}
                              aria-label={t(
                                "settings.postProcessing.localLlm.models.delete",
                              )}
                            >
                              <Trash2
                                className="w-3.5 h-3.5"
                                strokeWidth={1.75}
                              />
                            </Button>
                          </>
                        ) : (
                          <Button
                            variant="primary"
                            size="sm"
                            onClick={() => void handleDownloadModel(model.id)}
                            className="inline-flex items-center gap-1.5"
                          >
                            <Download
                              className="w-3.5 h-3.5"
                              strokeWidth={1.75}
                            />
                            <span>
                              {t(
                                "settings.postProcessing.localLlm.models.download",
                              )}
                            </span>
                          </Button>
                        )}
                      </div>
                    </div>

                    {progress && (
                      <div className="mt-2.5 space-y-1">
                        <div className="flex items-center justify-between text-xs text-ink-3 font-mono tabular-nums">
                          <span>
                            {formatBytes(progress.downloaded_bytes)} /{" "}
                            {formatBytes(progress.total_bytes)}
                          </span>
                          <span>{progress.percentage.toFixed(1)}%</span>
                        </div>
                        <div className="h-1.5 w-full rounded-full bg-background overflow-hidden">
                          <div
                            className="h-full bg-logo-primary transition-[width] duration-150"
                            style={{ width: `${progress.percentage}%` }}
                          />
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </SettingContainer>

          {/* Idle auto-unload & Low-VRAM KV cache */}
          <SettingContainer
            title={t("settings.postProcessing.localLlm.unloadTimeout.title")}
            description={t(
              "settings.postProcessing.localLlm.unloadTimeout.description",
            )}
            descriptionMode="tooltip"
            layout="horizontal"
            grouped={true}
          >
            <Dropdown
              options={unloadOptions}
              selectedValue={config.unload_timeout}
              onSelect={(v) =>
                void patchConfig({ unload_timeout: v as ModelUnloadTimeout })
              }
            />
          </SettingContainer>

          <ToggleSwitch
            checked={config.low_vram_kv_cache}
            onChange={(checked) =>
              void patchConfig({ low_vram_kv_cache: checked })
            }
            label={t("settings.postProcessing.localLlm.lowVramKv.title")}
            description={t(
              "settings.postProcessing.localLlm.lowVramKv.description",
            )}
            descriptionMode="tooltip"
            grouped={true}
          />

          {/* Compact numeric hardware settings */}
          <SettingContainer
            title={t("settings.postProcessing.localLlm.tuning.title")}
            description={t(
              "settings.postProcessing.localLlm.tuning.description",
            )}
            descriptionMode="tooltip"
            layout="stacked"
            grouped={true}
          >
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <label className="space-y-1 flex flex-col">
                <span className="text-xs text-ink-3">
                  {t("settings.postProcessing.localLlm.tuning.port")}
                </span>
                <Input
                  type="number"
                  variant="compact"
                  className="font-mono tabular-nums"
                  value={portDraft}
                  onChange={(e) => setPortDraft(e.target.value)}
                  onBlur={() => {
                    const parsed = Number.parseInt(portDraft, 10);
                    if (
                      Number.isFinite(parsed) &&
                      parsed >= 1024 &&
                      parsed <= 65535 &&
                      parsed !== config.port
                    ) {
                      void patchConfig({ port: parsed });
                    } else {
                      setPortDraft(String(config.port));
                    }
                  }}
                />
              </label>

              <label className="space-y-1 flex flex-col">
                <span className="text-xs text-ink-3">
                  {t("settings.postProcessing.localLlm.tuning.ctxSize")}
                </span>
                <Input
                  type="number"
                  variant="compact"
                  className="font-mono tabular-nums"
                  value={ctxDraft}
                  onChange={(e) => setCtxDraft(e.target.value)}
                  onBlur={() => {
                    const parsed = Number.parseInt(ctxDraft, 10);
                    if (
                      Number.isFinite(parsed) &&
                      parsed >= 512 &&
                      parsed <= 8192 &&
                      parsed !== config.ctx_size
                    ) {
                      void patchConfig({ ctx_size: parsed });
                    } else {
                      setCtxDraft(String(config.ctx_size));
                    }
                  }}
                />
              </label>

              <label className="space-y-1 flex flex-col">
                <span className="text-xs text-ink-3">
                  {t("settings.postProcessing.localLlm.tuning.gpuLayers")}
                </span>
                <Input
                  type="number"
                  variant="compact"
                  className="font-mono tabular-nums"
                  value={gpuLayersDraft}
                  onChange={(e) => setGpuLayersDraft(e.target.value)}
                  onBlur={() => {
                    const parsed = Number.parseInt(gpuLayersDraft, 10);
                    if (
                      Number.isFinite(parsed) &&
                      parsed >= 0 &&
                      parsed <= 999 &&
                      parsed !== config.gpu_layers
                    ) {
                      void patchConfig({ gpu_layers: parsed });
                    } else {
                      setGpuLayersDraft(String(config.gpu_layers));
                    }
                  }}
                />
              </label>

              <label className="space-y-1 flex flex-col">
                <span className="text-xs text-ink-3">
                  {t("settings.postProcessing.localLlm.tuning.timeoutSecs")}
                </span>
                <Input
                  type="number"
                  variant="compact"
                  className="font-mono tabular-nums"
                  value={timeoutDraft}
                  onChange={(e) => setTimeoutDraft(e.target.value)}
                  onBlur={() => {
                    const parsed = Number.parseInt(timeoutDraft, 10);
                    if (
                      Number.isFinite(parsed) &&
                      parsed >= 2 &&
                      parsed <= 60 &&
                      parsed !== config.request_timeout_secs
                    ) {
                      void patchConfig({ request_timeout_secs: parsed });
                    } else {
                      setTimeoutDraft(String(config.request_timeout_secs));
                    }
                  }}
                />
              </label>
            </div>
          </SettingContainer>

          {/* Optional path overrides */}
          <SettingContainer
            title={t("settings.postProcessing.localLlm.overrides.title")}
            description={t(
              "settings.postProcessing.localLlm.overrides.description",
            )}
            descriptionMode="tooltip"
            layout="stacked"
            grouped={true}
          >
            <div className="space-y-2.5">
              <div className="space-y-1">
                <span className="text-xs text-ink-3">
                  {t("settings.postProcessing.localLlm.overrides.ggufPath")}
                </span>
                <Input
                  type="text"
                  variant="compact"
                  className="w-full font-mono text-xs"
                  value={customModelPathDraft}
                  placeholder="C:\models\Qwen3-4B-Q4_K_M.gguf"
                  onChange={(e) => setCustomModelPathDraft(e.target.value)}
                  onBlur={() => {
                    const trimmed = customModelPathDraft.trim();
                    const next = trimmed.length > 0 ? trimmed : null;
                    if (next !== (config.custom_model_path ?? null)) {
                      void patchConfig({ custom_model_path: next });
                    }
                  }}
                />
              </div>

              <div className="space-y-1">
                <span className="text-xs text-ink-3">
                  {t("settings.postProcessing.localLlm.overrides.binaryPath")}
                </span>
                <Input
                  type="text"
                  variant="compact"
                  className="w-full font-mono text-xs"
                  value={serverBinaryPathDraft}
                  placeholder="C:\llama.cpp\llama-server.exe"
                  onChange={(e) => setServerBinaryPathDraft(e.target.value)}
                  onBlur={() => {
                    const trimmed = serverBinaryPathDraft.trim();
                    const next = trimmed.length > 0 ? trimmed : null;
                    if (next !== (config.server_binary_path ?? null)) {
                      void patchConfig({ server_binary_path: next });
                    }
                  }}
                />
              </div>
            </div>
          </SettingContainer>
        </>
      ) : (
        <>
          <SettingContainer
            title={t("settings.postProcessing.localLlm.external.baseUrlTitle")}
            description={t(
              "settings.postProcessing.localLlm.external.baseUrlDescription",
            )}
            descriptionMode="tooltip"
            layout="horizontal"
            grouped={true}
          >
            <Input
              type="text"
              variant="compact"
              className="min-w-[300px] font-mono text-xs"
              value={externalUrlDraft}
              placeholder="http://127.0.0.1:8080/v1"
              onChange={(e) => setExternalUrlDraft(e.target.value)}
              onBlur={() => {
                const trimmed = externalUrlDraft.trim();
                if (trimmed && trimmed !== config.external_base_url) {
                  void patchConfig({ external_base_url: trimmed });
                }
              }}
            />
          </SettingContainer>

          <SettingContainer
            title={t("settings.postProcessing.localLlm.external.modelTitle")}
            description={t(
              "settings.postProcessing.localLlm.external.modelDescription",
            )}
            descriptionMode="tooltip"
            layout="horizontal"
            grouped={true}
          >
            <Input
              type="text"
              variant="compact"
              className="min-w-[300px] font-mono text-xs"
              value={externalModelDraft}
              placeholder="qwen3:4b"
              onChange={(e) => setExternalModelDraft(e.target.value)}
              onBlur={() => {
                const trimmed = externalModelDraft.trim();
                if (trimmed !== config.external_model) {
                  void patchConfig({ external_model: trimmed });
                }
              }}
            />
          </SettingContainer>
        </>
      )}

      {/* Optional Cloud Fallback Provider */}
      <SettingContainer
        title={t("settings.postProcessing.localLlm.fallback.title")}
        description={t("settings.postProcessing.localLlm.fallback.description")}
        descriptionMode="tooltip"
        layout="horizontal"
        grouped={true}
      >
        <Dropdown
          options={fallbackProviderOptions}
          selectedValue={config.fallback_provider_id ?? ""}
          onSelect={(v) =>
            void patchConfig({ fallback_provider_id: v ? v : null })
          }
        />
      </SettingContainer>
    </>
  );
});

LocalLlmPanel.displayName = "LocalLlmPanel";
