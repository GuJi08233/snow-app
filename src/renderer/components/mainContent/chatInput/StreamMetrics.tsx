import { ArrowDown, Clock, Gauge, Pause, Play, Timer } from "lucide-react";
import { memo, useEffect, useRef, useState } from "react";
import { useI18n } from "../../../i18n";
import { formatDuration } from "../../../utils/formatDuration";
import { formatTtft } from "../../../utils/formatTtft";
import { Tooltip } from "../../common/Tooltip";

export type StreamMetricsProps = {
  /** Cumulative streamed tokens across every model iteration in the run. */
  tokenCount: number;
  /** Complete stream elapsed time accumulated across all run iterations. */
  elapsedMs: number;
  /** TTFT captured from the run's first model iteration. */
  ttftMs: number;
  /** 是否处于非流式模式：非流式无增量 chunk，停用 2s 卡顿归零逻辑并改显示上次响应耗时。 */
  isNonStreaming?: boolean;
  /** 非流式模式下最近一次已完成响应的端到端耗时（毫秒）。 */
  lastResponseMs?: number;
  /** Wall-clock timestamp (Date.now()) captured once when an agent loop
   *  starts, sourced from the active conversation session state. Drives the
   *  accumulating elapsed timer so it survives conversation switches between
   *  parallel streaming sessions. 0 when the loop is finished. */
  startedAt: number;
  /** Whether the agent loop is currently paused. */
  isPaused: boolean;
  /** Pause the agent loop (only valid while streaming and not already paused). */
  onPause: () => void;
  /** Resume a paused agent loop. */
  onResume: () => void;
};

const formatTokenCount = (count: number): string =>
  count >= 1000 ? `${(count / 1000).toFixed(1)}k` : String(count);

const formatTokPerSec = (tokens: number, elapsedMs: number): string => {
  if (elapsedMs <= 0 || tokens <= 0) return "--";
  const tps = (tokens / elapsedMs) * 1000;
  return tps >= 100 ? `${Math.round(tps)}` : tps.toFixed(1);
};

/**
 * 无新 token 到达超过该时长即视为输出卡住：tok/s 归 0 而非冻结在上一个值。
 * 流式期间正常 chunk 间隔远小于此阈值（指标 250ms 合并更新一次），
 * 不会误判正常慢速输出。
 */
const STALL_THRESHOLD_MS = 2000;

/**
 * Fixed streaming metrics bar displayed above the input box while the AI
 * is generating a response. Shows run-level token count, first-iteration
 * TTFT, cumulative stream speed, and wall-clock elapsed time.
 *
 * The elapsed timer is driven by `startedAt` — a wall-clock timestamp the
 * agent loop captures once when it begins and resets to 0 when it ends.
 * This is intentionally independent of `elapsedMs`, which contains the sum of
 * complete per-iteration stream durations used to calculate the run's tok/s.
 * Each parallel streaming conversation carries its own timer anchor, so
 * switching between them does not reset the displayed wall-clock duration.
 *
 * The pause/resume button is rendered on the left edge of the bar. It
 * allows the user to pause the agent loop before the next iteration
 * (i.e. before the next AI response) and resume it later. The button is
 * per-session because the pause controller is keyed by conversation id.
 */
export const StreamMetrics = memo(
  ({
    tokenCount,
    elapsedMs,
    ttftMs,
    isNonStreaming = false,
    lastResponseMs = 0,
    startedAt,
    isPaused,
    onPause,
    onResume,
  }: StreamMetricsProps): React.JSX.Element => {
    const { t } = useI18n();
    const latencyMs = isNonStreaming ? lastResponseMs : ttftMs;
    const hasLatency = typeof latencyMs === "number" && latencyMs > 0;
    const isActive = typeof startedAt === "number" && startedAt > 0;

    // Derive the accumulated elapsed time purely from `startedAt`. The anchor
    // lives in session state, so switching conversations swaps it atomically
    // without any local ref bookkeeping. A 500ms interval keeps the display
    // ticking; it re-subscribes whenever the anchor changes (new send, switch).
    const [localElapsed, setLocalElapsed] = useState(0);

    useEffect(() => {
      if (!isActive) {
        setLocalElapsed(0);
        return;
      }

      setLocalElapsed(Date.now() - startedAt);
      const interval = setInterval(() => {
        setLocalElapsed(Date.now() - startedAt);
      }, 500);

      return () => clearInterval(interval);
    }, [isActive, startedAt]);

    const elapsedDisplay = formatDuration(localElapsed);

    // 卡住检测：token 累计数最后发生变化的时间戳。`elapsedMs` 只随后端
    // chunk 到达而推进，流卡住时 tok/s 会冻结在上一个值，与"当前没有
    // 速度"不符。token 数（或 run 锚点，覆盖切换会话/新 run 场景）一变
    // 就重置锚点，超时无变化即判定卡住，tok/s 归 0。
    const lastTokenChangeRef = useRef({ count: tokenCount, at: Date.now() });
    useEffect(() => {
      lastTokenChangeRef.current = { count: tokenCount, at: Date.now() };
    }, [tokenCount, startedAt]);

    const hasTokens = tokenCount > 0;
    // 非流式下整段响应返回前不会收到增量 chunk，不适用流式 2 秒无新 token 的卡顿归零判定。
    const isStalled =
      !isNonStreaming &&
      isActive &&
      hasTokens &&
      Date.now() - lastTokenChangeRef.current.at >= STALL_THRESHOLD_MS;
    const tps =
      hasTokens && elapsedMs > 0
        ? isStalled
          ? "0"
          : formatTokPerSec(tokenCount, elapsedMs)
        : "--";
    const hasTps = tps !== "--";
    const pauseLabel = isPaused
      ? t("chat.streamMetrics.resume")
      : t("chat.streamMetrics.pause");
    const latencyTitle = isNonStreaming
      ? t("chat.streamMetrics.responseTimeTitle", {
          defaultValue: "Last response time (non-streaming)",
        })
      : t("chat.streamMetrics.ttftTitle");
    const tokensTitle = isNonStreaming
      ? t("chat.streamMetrics.nonStreamTokensTitle", {
          defaultValue:
            "Cumulative output tokens (non-streaming, updated after each response)",
        })
      : t("chat.streamMetrics.tokensTitle");
    const tpsTitle = isNonStreaming
      ? t("chat.streamMetrics.nonStreamTpsTitle", {
          defaultValue:
            "Average output speed (non-streaming, based on model response duration)",
        })
      : t("chat.streamMetrics.tpsTitle");

    return (
      <span className="stream-metrics">
        <Tooltip content={pauseLabel}>
          <button
            type="button"
            className={`stream-metrics-pause-btn${isPaused ? " is-paused" : ""}`}
            aria-label={pauseLabel}
            /* 必须包一层箭头函数：直接透传引用会把点击事件对象当作
               sessionKey 实参传进 handlePause/handleResume（二者首个参数
               是可选会话 key），导致按钮静默失效。 */
            onClick={() => {
              if (isPaused) {
                onResume();
              } else {
                onPause();
              }
            }}
          >
            {isPaused ? (
              <Play size={11} fill="currentColor" />
            ) : (
              <Pause size={11} fill="currentColor" />
            )}
          </button>
        </Tooltip>
        <span className="stream-metrics-sep" />
        <Tooltip content={t("chat.streamMetrics.elapsedTitle")}>
          <span
            className={`stream-metrics-metric stream-metrics-elapsed${
              isActive ? " is-active" : ""
            }`}
          >
            <Timer size={11} className="stream-metrics-icon" />
            <span className="stream-metrics-value">{elapsedDisplay}</span>
          </span>
        </Tooltip>
        <span className="stream-metrics-sep" />
        <Tooltip content={latencyTitle}>
          <span className="stream-metrics-metric stream-metrics-ttft">
            <Clock size={11} className="stream-metrics-icon" />
            <span className="stream-metrics-value">
              {hasLatency ? formatTtft(latencyMs) : "--"}
            </span>
          </span>
        </Tooltip>
        <span className="stream-metrics-sep" />
        <Tooltip content={tokensTitle}>
          <span
            className={`stream-metrics-metric stream-metrics-tokens${
              hasTokens ? " is-active" : ""
            }`}
          >
            <ArrowDown size={11} className="stream-metrics-icon" />
            <span className="stream-metrics-value">
              {hasTokens ? formatTokenCount(tokenCount) : "--"}
            </span>
            <span className="stream-metrics-label">tokens</span>
          </span>
        </Tooltip>
        <span className="stream-metrics-sep" />
        <Tooltip content={tpsTitle}>
          <span
            className={`stream-metrics-metric stream-metrics-tps${
              hasTps ? " is-active" : ""
            }`}
          >
            <Gauge size={11} className="stream-metrics-icon" />
            <span className="stream-metrics-value">{tps}</span>
            <span className="stream-metrics-label">tok/s</span>
          </span>
        </Tooltip>
      </span>
    );
  },
);

StreamMetrics.displayName = "StreamMetrics";
