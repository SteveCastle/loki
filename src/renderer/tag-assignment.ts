// Search results use actual playback seconds, including 0. Tag assignments
// reserve 0 for whole files and -1 for an explicit first-frame tag.
export type TagTarget = {
  path: string;
  timeStamp?: number;
  momentStart?: number;
  searchPreview?: boolean;
};

export function resultTagTime(item?: Partial<TagTarget> | null): number | null {
  const time = item?.timeStamp;
  if (
    (item?.momentStart == null && !item?.searchPreview) ||
    time == null || !Number.isFinite(time) || time < 0
  ) return null;
  return time === 0 ? -1 : time;
}

// A single assignment keeps the existing scalar IPC/HTTP contract. In a
// mixed batch the same path may occur at several distinct search hits.
export function listTagArgs(
  items: TagTarget[],
  label: string,
  category: string,
  preview: boolean
) {
  const paths = items.map((item) => item.path);
  const times = items.map(resultTagTime);
  if (items.length > 1 && times.some((t) => t != null)) {
    return [paths, label, category, null, preview, times.map((t) => t ?? 0)];
  }
  return [paths, label, category, times[0] ?? null, preview];
}
