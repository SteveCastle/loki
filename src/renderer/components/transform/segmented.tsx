import React from 'react';

export interface SegOption<T extends string | number> {
  value: T;
  label: string;
  sub?: string;
}

/** A row of mutually exclusive options (a radio group styled as one control). */
export function Segmented<T extends string | number>({
  value,
  options,
  onChange,
  label,
}: {
  value: T;
  options: Array<SegOption<T>>;
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div className="ts-seg" role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <button
          key={String(o.value)}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          className={`ts-seg-opt${o.value === value ? ' active' : ''}`}
          onClick={() => onChange(o.value)}
        >
          <span>{o.label}</span>
          {o.sub ? <small>{o.sub}</small> : null}
        </button>
      ))}
    </div>
  );
}
