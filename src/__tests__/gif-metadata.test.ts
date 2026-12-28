// The viewer times a GIF's loops in milliseconds, which is what the desktop
// app's reader gives it. The server answers in seconds (see openapi.yaml), so
// the web viewer has to convert.

const answer = (body: unknown) =>
  ({
    ok: true,
    status: 200,
    headers: { get: () => 'application/json' },
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as unknown as Response);

async function gifMetadataOnTheWeb(body: unknown) {
  (global as any).fetch = jest.fn(async () => answer(body));
  let platform: typeof import('../renderer/platform') | undefined;
  jest.isolateModules(() => {
    platform = require('../renderer/platform');
  });
  return platform!.getGifMetadata('a.gif');
}

it('turns the server’s seconds into milliseconds', async () => {
  expect(
    await gifMetadataOnTheWeb({ frameCount: 48, duration: 1.92 })
  ).toEqual({ frameCount: 48, duration: 1920 });
});

it('passes on that there is nothing to read', async () => {
  expect(await gifMetadataOnTheWeb(null)).toBeNull();
});
