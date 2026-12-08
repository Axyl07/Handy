import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { ArrowRight, Plus, X } from "lucide-react";
import type { DictionaryMapping } from "@/bindings";
import { useSettings } from "@/hooks/useSettings";
import { SettingContainer } from "@/components/ui";
import { Button } from "../../ui/Button";
import { Input } from "../../ui/Input";
import { CustomWords } from "../CustomWords";

export const PersonalDictionary: React.FC = React.memo(() => {
  const { t } = useTranslation();
  const { getSetting, updateSetting, isUpdating } = useSettings();
  const mappings = getSetting("dictionary_mappings") ?? [];

  const [spokenDraft, setSpokenDraft] = useState("");
  const [writtenDraft, setWrittenDraft] = useState("");

  const trimmedSpoken = spokenDraft.trim();
  const trimmedWritten = writtenDraft.trim();

  const handleAddMapping = () => {
    if (!trimmedSpoken || !trimmedWritten) return;

    const duplicate = mappings.some(
      (m) =>
        (m.spoken ?? "").toLowerCase() === trimmedSpoken.toLowerCase() &&
        m.written.toLowerCase() === trimmedWritten.toLowerCase(),
    );
    if (duplicate) {
      setSpokenDraft("");
      setWrittenDraft("");
      return;
    }

    const next: DictionaryMapping = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      spoken: trimmedSpoken,
      written: trimmedWritten,
    };
    void updateSetting("dictionary_mappings", [...mappings, next]);
    setSpokenDraft("");
    setWrittenDraft("");
  };

  const handleRemoveMapping = (id: string) => {
    void updateSetting(
      "dictionary_mappings",
      mappings.filter((m) => m.id !== id),
    );
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter") {
      e.preventDefault();
      handleAddMapping();
    }
  };

  return (
    <>
      <SettingContainer
        title={t("settings.postProcessing.dictionary.mappings.title")}
        description={t(
          "settings.postProcessing.dictionary.mappings.description",
        )}
        descriptionMode="tooltip"
        layout="stacked"
        grouped={true}
      >
        <div className="space-y-3">
          <div className="flex items-center gap-2">
            <Input
              type="text"
              variant="compact"
              className="flex-1 min-w-0"
              value={spokenDraft}
              onChange={(e) => setSpokenDraft(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={t(
                "settings.postProcessing.dictionary.mappings.spokenPlaceholder",
              )}
              disabled={isUpdating("dictionary_mappings")}
            />
            <ArrowRight
              className="w-4 h-4 text-ink-3 shrink-0"
              strokeWidth={1.5}
              aria-hidden="true"
            />
            <Input
              type="text"
              variant="compact"
              className="flex-1 min-w-0"
              value={writtenDraft}
              onChange={(e) => setWrittenDraft(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={t(
                "settings.postProcessing.dictionary.mappings.writtenPlaceholder",
              )}
              disabled={isUpdating("dictionary_mappings")}
            />
            <Button
              variant="primary"
              size="md"
              onClick={handleAddMapping}
              disabled={
                !trimmedSpoken ||
                !trimmedWritten ||
                isUpdating("dictionary_mappings")
              }
              className="inline-flex items-center gap-1 shrink-0"
            >
              <Plus className="w-3.5 h-3.5" strokeWidth={1.75} />
              <span>
                {t("settings.postProcessing.dictionary.mappings.add")}
              </span>
            </Button>
          </div>

          {mappings.length > 0 ? (
            <div className="rounded-lg border border-line divide-y divide-line overflow-hidden">
              {mappings.map((item) => (
                <div
                  key={item.id}
                  className="flex items-center justify-between gap-3 px-3 py-2 text-sm"
                >
                  <div className="flex items-center gap-2 min-w-0 flex-1">
                    <span className="text-ink-2 truncate">
                      {item.spoken || "—"}
                    </span>
                    <ArrowRight
                      className="w-3.5 h-3.5 text-ink-3 shrink-0"
                      strokeWidth={1.5}
                      aria-hidden="true"
                    />
                    <span className="font-medium text-text truncate">
                      {item.written}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleRemoveMapping(item.id)}
                    disabled={isUpdating("dictionary_mappings")}
                    aria-label={t(
                      "settings.postProcessing.dictionary.mappings.remove",
                      { word: item.written },
                    )}
                    className="p-1 rounded text-ink-3 hover:text-text hover:bg-wash transition-colors cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" strokeWidth={1.75} />
                  </button>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-ink-3">
              {t("settings.postProcessing.dictionary.mappings.empty")}
            </p>
          )}
        </div>
      </SettingContainer>

      <CustomWords descriptionMode="tooltip" grouped={true} />
    </>
  );
});

PersonalDictionary.displayName = "PersonalDictionary";
