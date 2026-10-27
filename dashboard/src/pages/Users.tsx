import { useState } from 'react'

import {
  useCreateUser,
  useDeleteUser,
  useUpdateUser,
  useUserPromptSets,
  useUsers,
} from '../api/hooks'
import { PLANS, type CreateUser, type Plan, type UpdateUser, type User } from '../api/types'
import { useAuth } from '../auth/session'
import {
  Badge,
  Confirm,
  Empty,
  ErrorNote,
  Field,
  Modal,
  PageHeader,
  Spinner,
  Time,
} from '../components/ui'

/**
 * Accounts: who may sign in here, and who may only read the configuration over the API.
 *
 * Sign-ups from the desktop client wait here for approval: they cannot log in until an admin
 * presses Approve, and Reject deletes them. Accounts made with New user are approved already.
 *
 * Every account is on a plan -- free until an admin changes it in the Edit dialog. Prompt sets
 * opens a read-only view of the answer prompts a Pro or Max user has written for themselves.
 *
 * The page mirrors the server's refusals rather than pre-empting them. Your own row cannot be
 * deleted and the last admin cannot be demoted -- both are enforced in the database, inside the
 * transaction that would make the change, so the button is disabled *and* the 409 is displayed
 * where it happened. Pre-empting alone would be a lie the moment a second admin is deleted in
 * another window.
 */
export default function UsersPage() {
  const { user: me } = useAuth()
  const users = useUsers()
  const approve = useUpdateUser()
  const [creating, setCreating] = useState(false)
  const [editing, setEditing] = useState<User | null>(null)
  const [deleting, setDeleting] = useState<User | null>(null)
  const [viewingSets, setViewingSets] = useState<User | null>(null)

  const admins = (users.data ?? []).filter((user) => user.role === 'admin').length
  const pending = (users.data ?? []).filter((user) => !user.approved).length

  return (
    <div className="space-y-5">
      <PageHeader
        title="Users"
        description="An admin may change everything on this server, including the provider keys. A user may only read the answer settings over the API — not sign in here."
      >
        <button type="button" className="btn-primary" onClick={() => setCreating(true)}>
          New user
        </button>
      </PageHeader>

      <ErrorNote error={users.error} />
      <ErrorNote error={approve.error} />
      {pending > 0 ? (
        <p className="rounded-md border border-amber-900/60 bg-amber-950/30 px-3 py-2 text-sm text-amber-200">
          {pending === 1 ? '1 account is' : `${pending} accounts are`} waiting for approval. They
          cannot sign in until you approve them.
        </p>
      ) : null}

      <div className="panel overflow-hidden">
        <table className="w-full border-collapse">
          <thead className="border-b border-zinc-800 bg-zinc-900">
            <tr>
              <th className="th">Email</th>
              <th className="th">Name</th>
              <th className="th">Role</th>
              <th className="th">Plan</th>
              <th className="th">Last login</th>
              <th className="th">Created</th>
              <th className="th sr-only">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/70">
            {users.data?.map((user) => (
              <tr key={user.id} className="hover:bg-zinc-900/50">
                <td className="td font-medium">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-[13px]">{user.email}</span>
                    {user.id === me?.id ? <Badge tone="info">you</Badge> : null}
                  </div>
                </td>
                <td className="td text-zinc-300">{user.name}</td>
                <td className="td">
                  <div className="flex items-center gap-1.5">
                    <Badge tone={user.role === 'admin' ? 'good' : 'neutral'}>{user.role}</Badge>
                    {user.approved ? null : <Badge tone="warn">waiting for approval</Badge>}
                  </div>
                </td>
                <td className="td">
                  <Badge tone={user.plan === 'free' ? 'neutral' : 'info'}>{user.plan}</Badge>
                </td>
                <td className="td text-zinc-400">
                  {user.last_login_at ? (
                    <span className="flex items-center gap-2">
                      <Time at={user.last_login_at} relative />
                      {user.active_tokens > 0 ? (
                        <Badge tone="info" title={`${user.active_tokens} live token(s)`}>
                          signed in
                        </Badge>
                      ) : null}
                    </span>
                  ) : (
                    <span className="text-zinc-600">never</span>
                  )}
                </td>
                <td className="td text-zinc-400">
                  <Time at={user.created_at} relative />
                </td>
                <td className="td text-right">
                  <div className="flex justify-end gap-3">
                    {user.approved ? null : (
                      <button
                        type="button"
                        className="btn-link text-emerald-300 hover:text-emerald-200"
                        disabled={approve.isPending}
                        onClick={() => approve.mutate({ id: user.id, body: { approved: true } })}
                      >
                        Approve
                      </button>
                    )}
                    <button type="button" className="btn-link" onClick={() => setViewingSets(user)}>
                      Prompt sets
                    </button>
                    <button type="button" className="btn-link" onClick={() => setEditing(user)}>
                      Edit
                    </button>
                    <button
                      type="button"
                      className="btn-link text-red-300 hover:text-red-200"
                      onClick={() => setDeleting(user)}
                      disabled={user.id === me?.id}
                      title={
                        user.id === me?.id
                          ? 'This is the account you are signed in as. Another admin can delete it.'
                          : undefined
                      }
                    >
                      {user.approved ? 'Delete' : 'Reject'}
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {users.isLoading ? (
          <div className="px-4 py-6">
            <Spinner label="Loading accounts" />
          </div>
        ) : null}
        {users.data?.length === 0 ? <Empty>No accounts yet.</Empty> : null}
      </div>

      {creating ? <CreateDialog onClose={() => setCreating(false)} /> : null}
      {editing ? (
        <EditDialog
          user={editing}
          isSelf={editing.id === me?.id}
          lastAdmin={editing.role === 'admin' && admins <= 1}
          onClose={() => setEditing(null)}
        />
      ) : null}
      {deleting ? <DeleteDialog user={deleting} onClose={() => setDeleting(null)} /> : null}
      {viewingSets ? (
        <PromptSetsDialog user={viewingSets} onClose={() => setViewingSets(null)} />
      ) : null}
    </div>
  )
}

function CreateDialog({ onClose }: { onClose: () => void }) {
  const create = useCreateUser()
  const [form, setForm] = useState<CreateUser>({
    email: '',
    name: '',
    role: 'user',
    password: '',
  })

  return (
    <Modal title="New user" onClose={onClose}>
      <form
        className="space-y-4"
        onSubmit={(event) => {
          event.preventDefault()
          create.mutate(form, { onSuccess: onClose })
        }}
      >
        <Field label="Email">
          <input
            className="input"
            type="email"
            required
            autoFocus
            value={form.email}
            onChange={(event) => setForm({ ...form, email: event.target.value })}
          />
        </Field>
        <Field label="Name">
          <input
            className="input"
            required
            value={form.name}
            onChange={(event) => setForm({ ...form, name: event.target.value })}
          />
        </Field>
        <Field
          label="Role"
          hint="Only an admin can sign in to this dashboard or change any setting."
        >
          <select
            className="input"
            value={form.role}
            onChange={(event) =>
              setForm({ ...form, role: event.target.value as CreateUser['role'] })
            }
          >
            <option value="user">user</option>
            <option value="admin">admin</option>
          </select>
        </Field>
        <Field
          label="Password"
          hint="At least 12 characters. You are setting it; there is no invite email and no reset link — an admin sets a new one here."
        >
          <input
            className="input"
            type="password"
            minLength={12}
            required
            autoComplete="new-password"
            value={form.password}
            onChange={(event) => setForm({ ...form, password: event.target.value })}
          />
        </Field>

        <ErrorNote error={create.error} />
        <div className="flex justify-end gap-2">
          <button type="button" className="btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <button type="submit" className="btn-primary" disabled={create.isPending}>
            {create.isPending ? 'Creating…' : 'Create user'}
          </button>
        </div>
      </form>
    </Modal>
  )
}

function EditDialog({
  user,
  isSelf,
  lastAdmin,
  onClose,
}: {
  user: User
  isSelf: boolean
  lastAdmin: boolean
  onClose: () => void
}) {
  const update = useUpdateUser()
  const [name, setName] = useState(user.name)
  const [role, setRole] = useState(user.role)
  const [password, setPassword] = useState('')
  const [approved, setApproved] = useState(user.approved)
  const [plan, setPlan] = useState<Plan>(user.plan)

  // Only what changed, which is what PATCH means here: anything not named is left alone.
  const body: UpdateUser = {}
  if (name !== user.name) body.name = name
  if (role !== user.role) body.role = role
  if (password) body.password = password
  if (approved !== user.approved) body.approved = approved
  if (plan !== user.plan) body.plan = plan
  // An admin is always approved; the server refuses otherwise, and approves on promotion.
  const approvalLocked = isSelf || role === 'admin'
  const nothingToDo = Object.keys(body).length === 0
  const willSignOut = isSelf && (password !== '' || role === 'user')

  return (
    <Modal title={user.email} onClose={onClose}>
      <form
        className="space-y-4"
        onSubmit={(event) => {
          event.preventDefault()
          update.mutate({ id: user.id, body }, { onSuccess: onClose })
        }}
      >
        <Field label="Name">
          <input
            className="input"
            required
            value={name}
            onChange={(event) => setName(event.target.value)}
          />
        </Field>
        <Field
          label="Role"
          hint={
            lastAdmin
              ? 'This is the only admin account. Demoting it would leave nobody who can change this server, so the server refuses.'
              : 'A demotion revokes their tokens immediately rather than at expiry.'
          }
        >
          <select
            className="input"
            value={role}
            disabled={lastAdmin}
            onChange={(event) => setRole(event.target.value as User['role'])}
          >
            <option value="user">user</option>
            <option value="admin">admin</option>
          </select>
        </Field>
        <Field
          label="Access"
          hint={
            approvalLocked
              ? 'An admin account is always approved.'
              : 'A waiting account cannot sign in. Putting an approved one back to waiting signs it out.'
          }
        >
          <select
            className="input"
            value={approvalLocked ? 'approved' : approved ? 'approved' : 'waiting'}
            disabled={approvalLocked}
            onChange={(event) => setApproved(event.target.value === 'approved')}
          >
            <option value="approved">approved — can sign in</option>
            <option value="waiting">waiting for approval</option>
          </select>
        </Field>
        <Field label="Plan">
          <select
            className="input"
            value={plan}
            onChange={(event) => setPlan(event.target.value as Plan)}
          >
            {PLANS.map((option) => (
              <option key={option} value={option}>
                {option}
              </option>
            ))}
          </select>
        </Field>
        <Field
          label="New password"
          hint="Leave blank to keep the current one. Setting it signs this account out of every window."
        >
          <input
            className="input"
            type="password"
            minLength={12}
            autoComplete="new-password"
            placeholder="unchanged"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
          />
        </Field>

        {willSignOut ? (
          <p className="rounded-md border border-amber-900/60 bg-amber-950/30 px-3 py-2 text-sm text-amber-200">
            This is your own account, so this change will sign you out.
          </p>
        ) : null}
        <ErrorNote error={update.error} />
        <div className="flex justify-end gap-2">
          <button type="button" className="btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <button
            type="submit"
            className="btn-primary"
            disabled={update.isPending || nothingToDo}
            title={nothingToDo ? 'Nothing has changed' : undefined}
          >
            {update.isPending ? 'Saving…' : 'Save changes'}
          </button>
        </div>
      </form>
    </Modal>
  )
}

function DeleteDialog({ user, onClose }: { user: User; onClose: () => void }) {
  const remove = useDeleteUser()
  if (!user.approved) {
    return (
      <Confirm
        title="Reject sign-up"
        confirmLabel="Reject and delete"
        pending={remove.isPending}
        error={remove.error}
        onConfirm={() => remove.mutate(user.id, { onSuccess: onClose })}
        onClose={onClose}
      >
        <p>
          <span className="font-mono">{user.email}</span> will be deleted. They can sign up
          again, and will wait for approval again.
        </p>
      </Confirm>
    )
  }
  return (
    <Confirm
      title="Delete account"
      confirmLabel="Delete account"
      pending={remove.isPending}
      error={remove.error}
      onConfirm={() => remove.mutate(user.id, { onSuccess: onClose })}
      onClose={onClose}
    >
      <p>
        <span className="font-mono">{user.email}</span> will be deleted and signed out
        everywhere.
      </p>
      <p className="text-zinc-400">
        Any sessions they recorded are kept — the transcripts simply stop naming an owner.
      </p>
    </Confirm>
  )
}

/** A user's prompt sets, read only. Listed whatever their plan, which the header says. */
function PromptSetsDialog({ user, onClose }: { user: User; onClose: () => void }) {
  const sets = useUserPromptSets(user.id)
  const usable = user.plan === 'pro' || user.plan === 'max'
  return (
    <Modal title={`Prompt sets — ${user.email}`} onClose={onClose} wide>
      <div className="space-y-4">
        <p className="text-sm text-zinc-400">
          {usable
            ? 'Their own answer prompts. A session they start with one is answered under its prompts instead of the server’s.'
            : `On the ${user.plan} plan, so their sessions use the server’s prompts. Sets kept from a Pro or Max plan are listed but not used.`}
        </p>
        <ErrorNote error={sets.error} />
        {sets.isLoading ? <Spinner label="Loading prompt sets" /> : null}
        {sets.data?.length === 0 ? <Empty>No prompt sets.</Empty> : null}
        <div className="max-h-[65vh] space-y-3 overflow-y-auto">
          {sets.data?.map((set) => (
            <div key={set.id} className="rounded-md border border-zinc-800 p-4">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="text-sm font-semibold text-zinc-100">{set.tag}</h3>
                <span className="text-xs text-zinc-500">
                  edited <Time at={set.updated_at} relative />
                </span>
              </div>
              <PromptText label="Answer prompt" text={set.answer_contract} />
              <PromptText label="Quick answer prompt" text={set.quick_contract} />
            </div>
          ))}
        </div>
      </div>
    </Modal>
  )
}

function PromptText({ label, text }: { label: string; text: string }) {
  return (
    <details className="group mt-3">
      <summary className="cursor-pointer select-none text-xs font-medium text-zinc-400 hover:text-zinc-200">
        {label}
        <span className="ml-2 font-mono text-zinc-600">{text.length.toLocaleString()} chars</span>
      </summary>
      <p className="mt-2 max-h-72 overflow-y-auto whitespace-pre-wrap rounded-md bg-zinc-950/60 p-3 text-[13px] leading-relaxed text-zinc-300 ring-1 ring-inset ring-zinc-800">
        {text}
      </p>
    </details>
  )
}
