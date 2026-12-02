import type { ReactNode } from 'react'
import { Tabs } from '@base-ui/react/tabs'

type ResultTabsProps = {
  candidateCount: number
  fields: ReactNode
  candidates: ReactNode
  json: ReactNode
}

const tabClassName =
  'flex-1 rounded-md px-3 py-1.5 text-sm font-medium text-muted-foreground outline-none transition-colors hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50 aria-selected:bg-background aria-selected:text-foreground aria-selected:shadow-sm'

export function ResultTabs({ candidateCount, fields, candidates, json }: ResultTabsProps) {
  return (
    <Tabs.Root defaultValue="fields" className="flex min-w-0 flex-col gap-4 rounded-xl border bg-card p-4">
      <Tabs.List aria-label="Result views" className="flex gap-1 rounded-lg bg-muted p-1">
        <Tabs.Tab value="fields" className={tabClassName}>
          Fields
        </Tabs.Tab>
        <Tabs.Tab value="candidates" className={tabClassName}>
          Candidates ({candidateCount})
        </Tabs.Tab>
        <Tabs.Tab value="json" className={tabClassName}>
          JSON
        </Tabs.Tab>
      </Tabs.List>
      <Tabs.Panel value="fields" className="min-w-0 outline-none">
        {fields}
      </Tabs.Panel>
      <Tabs.Panel value="candidates" className="min-w-0 outline-none">
        {candidates}
      </Tabs.Panel>
      <Tabs.Panel value="json" className="min-w-0 outline-none">
        {json}
      </Tabs.Panel>
    </Tabs.Root>
  )
}
