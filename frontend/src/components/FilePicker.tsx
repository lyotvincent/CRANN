import { useRef } from 'react'

export default function FilePicker({ label, accept, filename, onFile, compact = false }: {
  label: string
  accept: string
  filename?: string
  compact?: boolean
  onFile: (file: File) => void
}) {
  const input = useRef<HTMLInputElement>(null)
  return <div className={compact ? "query-file-picker-compact" : "query-file-picker"}>
    {!compact && <span>{label}</span>}
    <input ref={input} type="file" accept={accept} hidden onChange={event => {
      const file = event.currentTarget.files?.[0]
      event.currentTarget.value = ''
      if (file) onFile(file)
    }} />
    <div className="query-file-picker-control">
      <button type="button" className="action-secondary" aria-label={label} onClick={() => input.current?.click()}>{compact && filename ? 'Change file' : 'Choose file'}</button>
      <span role="status" title={filename}>{filename || 'No file selected'}</span>
    </div>
  </div>
}
