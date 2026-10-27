/**
 * Every server read and write this app makes, as react-query hooks.
 *
 * One file, so that what invalidates what is visible in one place. The rule is uniform: a write
 * invalidates the list it changed, and a write whose response *is* the new state (the config
 * routes all answer with the full snapshot) seeds the cache with it instead of refetching -- the
 * server went to the trouble of returning the state it produced, and a second GET could come
 * back from a different revision.
 */

import {
  useInfiniteQuery,
  useMutation,
  useQuery,
  useQueryClient,
  type QueryClient,
} from '@tanstack/react-query'

import { api } from './client'
import type {
  ConfigSnapshot,
  CreateUser,
  Health,
  PromptSet,
  SessionDetail,
  SessionPage,
  TranscriptPage,
  UpdateUser,
  User,
  UserList,
  WhisperSnapshot,
} from './types'

export const keys = {
  users: ['users'] as const,
  userPromptSets: (id: string) => ['users', id, 'prompt-sets'] as const,
  sessions: ['sessions'] as const,
  session: (id: string) => ['sessions', id] as const,
  transcript: (id: string) => ['sessions', id, 'transcript'] as const,
  config: ['config'] as const,
  whisper: ['config', 'whisper'] as const,
  health: ['health'] as const,
}

// ------------------------------------------------------------------ users

export function useUsers() {
  return useQuery({
    queryKey: keys.users,
    queryFn: () => api<UserList>('/v1/users'),
    select: (data) => data.users,
  })
}

/** One account's prompt sets. Read only: they are the user's to change. */
export function useUserPromptSets(id: string) {
  return useQuery({
    queryKey: keys.userPromptSets(id),
    queryFn: () =>
      api<{ prompt_sets: PromptSet[] }>(`/v1/users/${encodeURIComponent(id)}/prompt-sets`),
    select: (data) => data.prompt_sets,
  })
}

export function useCreateUser() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: CreateUser) => api<User>('/v1/users', { method: 'POST', body }),
    onSuccess: () => invalidate(client, keys.users),
  })
}

export function useUpdateUser() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ id, body }: { id: string; body: UpdateUser }) =>
      api<User>(`/v1/users/${id}`, { method: 'PATCH', body }),
    onSuccess: () => invalidate(client, keys.users),
  })
}

export function useDeleteUser() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => api<void>(`/v1/users/${id}`, { method: 'DELETE' }),
    onSuccess: () => invalidate(client, keys.users),
  })
}

// ------------------------------------------------------------------ sessions

export function useSessions() {
  return useInfiniteQuery({
    queryKey: keys.sessions,
    queryFn: ({ pageParam }) =>
      api<SessionPage>(`/v1/sessions?limit=50${pageParam ? `&cursor=${pageParam}` : ''}`),
    initialPageParam: '',
    // Keyset paging: the cursor is opaque and comes back from the server, so there is nothing
    // here that assumes how it is built.
    getNextPageParam: (last) => last.next_cursor ?? undefined,
  })
}

export function useSession(id: string) {
  return useQuery({
    queryKey: keys.session(id),
    queryFn: () => api<SessionDetail>(`/v1/sessions/${id}`),
  })
}

export function useTranscript(id: string) {
  return useInfiniteQuery({
    queryKey: keys.transcript(id),
    queryFn: ({ pageParam }) =>
      api<TranscriptPage>(
        `/v1/sessions/${id}/transcript?limit=200${pageParam ? `&after_turn_no=${pageParam}` : ''}`,
      ),
    initialPageParam: 0,
    getNextPageParam: (last) => last.next_after_turn_no ?? undefined,
  })
}

export function useDeleteSession() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => api<void>(`/v1/sessions/${id}`, { method: 'DELETE' }),
    onSuccess: (_result, id) => {
      client.removeQueries({ queryKey: keys.session(id) })
      return invalidate(client, keys.sessions)
    },
  })
}

// ------------------------------------------------------------------ settings

export function useConfig() {
  return useQuery({ queryKey: keys.config, queryFn: () => api<ConfigSnapshot>('/v1/config/llm') })
}

/** Every config write answers with the whole snapshot, so each of these seeds the cache. */
function useConfigMutation<T>(request: (input: T) => Promise<ConfigSnapshot>) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: request,
    onSuccess: (snapshot) => client.setQueryData(keys.config, snapshot),
  })
}

export function usePatchConfig() {
  return useConfigMutation((body: Record<string, unknown>) =>
    api<ConfigSnapshot>('/v1/config/llm', { method: 'PATCH', body }),
  )
}

export function useResetField() {
  return useConfigMutation((field: string) =>
    api<ConfigSnapshot>(`/v1/config/llm/${field}`, { method: 'DELETE' }),
  )
}

export function useAddKey() {
  return useConfigMutation(({ provider, key }: { provider: string; key: string }) =>
    api<ConfigSnapshot>(`/v1/config/llm/keys/${provider}`, { method: 'POST', body: { key } }),
  )
}

export function useDeleteKey() {
  return useConfigMutation(({ provider, fingerprint }: { provider: string; fingerprint: string }) =>
    api<ConfigSnapshot>(`/v1/config/llm/keys/${provider}/${fingerprint}`, { method: 'DELETE' }),
  )
}

export function useClearCooldown() {
  return useConfigMutation(({ provider, fingerprint }: { provider: string; fingerprint: string }) =>
    api<ConfigSnapshot>(`/v1/config/llm/keys/${provider}/${fingerprint}/cooldown`, {
      method: 'DELETE',
    }),
  )
}

// ------------------------------------------------------------------ whisper

export function useWhisperConfig() {
  return useQuery({
    queryKey: keys.whisper,
    queryFn: () => api<WhisperSnapshot>('/v1/config/whisper'),
    // While a new model loads, poll until it is in.
    refetchInterval: (query) => (query.state.data?.loading ? 2000 : false),
  })
}

function useWhisperMutation<T>(request: (input: T) => Promise<WhisperSnapshot>) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: request,
    onSuccess: (snapshot) => client.setQueryData(keys.whisper, snapshot),
  })
}

export function usePatchWhisper() {
  return useWhisperMutation((body: Record<string, unknown>) =>
    api<WhisperSnapshot>('/v1/config/whisper', { method: 'PATCH', body }),
  )
}

export function useResetWhisper() {
  return useWhisperMutation((field: string) =>
    api<WhisperSnapshot>(`/v1/config/whisper/${field}`, { method: 'DELETE' }),
  )
}

// ------------------------------------------------------------------ health

export function useHealth() {
  return useQuery({
    queryKey: keys.health,
    // Fetched directly rather than through `api`, because a 503 here is an answer and not an
    // error: /healthz returns one until the whisper model has finished loading, and the body
    // it returns is the thing worth showing. Unauthenticated, and the only endpoint that is.
    queryFn: async (): Promise<Health> => (await fetch('/healthz')).json(),
    retry: false,
    refetchInterval: 30_000,
  })
}

function invalidate(client: QueryClient, queryKey: readonly unknown[]) {
  return client.invalidateQueries({ queryKey })
}
