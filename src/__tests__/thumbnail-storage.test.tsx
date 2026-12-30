import { render, fireEvent, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import ThumbnailStorage from '../renderer/components/controls/thumbnail-storage';

jest.mock('../renderer/platform', () => ({
  isElectron: false,
  mediaServerBase: 'http://server',
}));

const policy = {
  searchHours: 24,
  searchMiB: 1024,
  imageDays: 180,
  largeDays: 60,
  videoDays: 180,
  maxMiB: 0,
  automatic: true,
  observe: true,
  webpQuality: 85,
};
const snapshot = {
  policy,
  stats: {
    count: 14,
    bytes: 2048,
    sources: 7,
    moments: 2,
    shared: 1,
    protected: 3,
    reclaimableBytes: 512,
    byPurpose: { search: { count: 2, bytes: 512 } },
  },
  root: 'C:/media/thumbs',
  busy: false,
  message: '',
};
const reply = (data: unknown, status = 200) => ({
  ok: status < 400,
  status,
  json: async () => data,
});
const request = jest.fn();
const originalFetch = global.fetch;
beforeEach(() => {
  if (!AbortSignal.timeout)
    AbortSignal.timeout = () => new AbortController().signal;
  request.mockReset().mockResolvedValue(reply(snapshot));
  global.fetch = request;
});
afterEach(() => {
  global.fetch = originalFetch;
});

function openStorage(token: string | null = 'secret') {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <ThumbnailStorage token={token} />
    </QueryClientProvider>
  );
  expect(request).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText('Thumbnail storage'));
}

function posts() {
  return request.mock.calls
    .filter(([, options]) => options.method === 'POST')
    .map(([, options]) => JSON.parse(options.body));
}

it('shows usage on demand and saves a complete policy including explicit zero limits', async () => {
  openStorage();
  const usage = await screen.findByText('2.0 KiB');
  expect(request).toHaveBeenCalledWith(
    'http://server/api/thumbnails/cache',
    expect.objectContaining({
      method: 'GET',
      headers: { Authorization: 'Bearer secret' },
    })
  );
  fireEvent.click(usage);
  expect(screen.getByText(snapshot.root)).toBeTruthy();
  fireEvent.click(screen.getByText('Retention and quality'));
  fireEvent.change(screen.getByLabelText('Search age (hours)'), {
    target: { value: '0' },
  });
  fireEvent.click(screen.getByLabelText('Limit cleanup to search previews'));
  expect((screen.getByText('Clean up') as HTMLButtonElement).disabled).toBe(
    true
  );

  const saved = { ...policy, searchHours: 0, observe: false };
  request
    .mockResolvedValueOnce(reply({ message: 'Updated' }))
    .mockResolvedValueOnce(reply({ ...snapshot, policy: saved }));
  fireEvent.click(screen.getByText('Save changes'));
  await screen.findByText('Updated');
  expect(posts()).toEqual([{ action: 'save', policy: saved }]);
  expect(
    (screen.getByLabelText('Search age (hours)') as HTMLInputElement).value
  ).toBe('0');
});

it('rejects invalid quality and restores the server policy on discard', async () => {
  openStorage();
  fireEvent.click(await screen.findByText('Retention and quality'));
  const quality = screen.getByLabelText(/WebP quality/) as HTMLInputElement;
  fireEvent.change(quality, { target: { value: '0' } });
  fireEvent.click(screen.getByText('Save changes'));
  expect(posts()).toHaveLength(0);
  fireEvent.click(screen.getByText('Discard'));
  expect(quality.value).toBe(String(policy.webpQuality));
});

it('asks before deleting, waits for maintenance, and shows the final server report', async () => {
  openStorage();
  const action = await screen.findByText('Clear search previews');
  fireEvent.click(action);
  fireEvent.click(action);
  fireEvent.click(screen.getByText('Cancel'));
  expect(posts()).toHaveLength(0);
  request
    .mockResolvedValueOnce(reply({ message: 'Started' }, 202))
    .mockResolvedValueOnce(
      reply({ ...snapshot, busy: true, message: 'Checking previews' })
    )
    .mockResolvedValueOnce(
      reply({ ...snapshot, message: 'Removed 2 previews' })
    );
  fireEvent.click(action);
  fireEvent.click(screen.getByText('Confirm'));
  await screen.findByText('Checking previews');
  expect((screen.getByText('Analyze') as HTMLButtonElement).disabled).toBe(
    true
  );
  await screen.findByText('Removed 2 previews', {}, { timeout: 3000 });
  expect(posts()).toEqual([{ action: 'clear-search' }]);
  expect((screen.getByText('Analyze') as HTMLButtonElement).disabled).toBe(
    false
  );
});

it.each([
  ['Scan files', 'inventory', false],
  ['Reconcile', 'reconcile', false],
  ['Rebuild index', 'rebuild', true],
  ['Consolidate', 'consolidate', true],
  ['Analyze', 'analyze', false],
  ['Clean up', 'clean', true],
])(
  'routes %s to the corresponding cache action',
  async (label, action, confirm) => {
    openStorage();
    fireEvent.click(await screen.findByText('Cache maintenance'));
    request.mockResolvedValueOnce(reply({ message: 'Job finished' }));
    fireEvent.click(screen.getByText(label as string));
    if (confirm) {
      expect(posts()).toHaveLength(0);
      fireEvent.click(screen.getByText('Confirm'));
    }
    await screen.findByText('Job finished');
    expect(posts()).toEqual([{ action }]);
  }
);

it('does not contact the server before sign-in', () => {
  openStorage(null);
  expect(screen.getByText(/Sign in/)).toBeTruthy();
  expect(request).not.toHaveBeenCalled();
});

it('keeps settings unavailable when the media server is offline', async () => {
  request.mockRejectedValueOnce(new Error('network error'));
  openStorage();
  expect((await screen.findByRole('alert')).textContent).toContain(
    'Cannot reach'
  );
  expect(screen.queryByText('Clean up')).toBeNull();
});

it('offers retry for an older server and keeps failed maintenance retryable', async () => {
  request.mockResolvedValueOnce(reply(null, 404));
  openStorage();
  expect((await screen.findByRole('alert')).textContent).toContain(
    'Update the media server'
  );
  fireEvent.click(screen.getByText('Retry'));
  const analyze = await screen.findByText('Analyze');
  request.mockResolvedValueOnce(
    reply({ error: 'Maintenance unavailable' }, 409)
  );
  fireEvent.click(analyze);
  await screen.findByText('Maintenance unavailable');
  await waitFor(() =>
    expect((analyze as HTMLButtonElement).disabled).toBe(false)
  );
  fireEvent.click(analyze);
  await screen.findByText('Done.');
  expect(posts()).toEqual([{ action: 'analyze' }, { action: 'analyze' }]);
});
