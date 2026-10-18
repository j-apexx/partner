/**
 * The system prompt a new install starts with.
 *
 * In `client_cli` this is a constant you edit in `config.py` before your interview; here it is a
 * field on the dashboard, stored per install, and this is only the text it is seeded with. That
 * is the one piece of the CLI's design this client deliberately changes: *what* to say depends
 * on the role, which only the candidate knows, and editing a Python constant is a strange thing
 * to ask of somebody five minutes before an interview.
 *
 * Only what is particular to one interview belongs here: the role, the company, the job
 * description, my background. Everything that is the same for every interview -- how to read
 * the transcript, what a strong answer has in it, which question to answer, whether to ask
 * anything back, formatting -- is the server's: it sends its own brief before this text and
 * its output contract after it (see `server/src/contracts.py`), and the contract goes last, so
 * an instruction here that contradicted it would simply lose.
 */
export const DEFAULT_SYSTEM_PROMPT = `I am interviewing for a job.`
