/**
 * Integración API → servicio de investigación real (no simulado).
 * Se ejecuta solo si RESEARCH_URL está definida (p. ej. contra el servicio en modo demo o el de Docker Compose).
 */
import { INestApplication } from '@nestjs/common';
import { Test } from '@nestjs/testing';
import request from 'supertest';
import { AppModule } from '../src/app.module';

const enabled = !!process.env.RESEARCH_URL;
const d = enabled ? describe : describe.skip;

function png(r: number, g: number, b: number): Buffer {
  // PNG 64x64 de color sólido generado sin dependencias (zlib)
  const zlib = require('zlib');
  const w = 64, h = 64;
  const raw = Buffer.alloc((w * 3 + 1) * h);
  for (let y = 0; y < h; y++) {
    raw[y * (w * 3 + 1)] = 0;
    for (let x = 0; x < w; x++) raw.set([r, g, b], y * (w * 3 + 1) + 1 + x * 3);
  }
  const crcTable = Array.from({ length: 256 }, (_, n) => {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    return c >>> 0;
  });
  const crc = (buf: Buffer) => {
    let c = 0xffffffff;
    for (const byte of buf) c = crcTable[(c ^ byte) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type: string, data: Buffer) => {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
    const td = Buffer.concat([Buffer.from(type), data]);
    const c = Buffer.alloc(4); c.writeUInt32BE(crc(td));
    return Buffer.concat([len, td, c]);
  };
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 2;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}

d('stack completo (API NestJS → servicio de investigación)', () => {
  let app: INestApplication;
  beforeAll(async () => {
    const mod = await Test.createTestingModule({ imports: [AppModule] }).compile();
    app = mod.createNestApplication();
    await app.init();
  });
  afterAll(() => app.close());

  it('ingesta, busca y reconstruye una imagen', async () => {
    const red = png(220, 20, 20);
    const up = await request(app.getHttpServer()).post('/images').attach('file', red, { filename: 'rojo.png', contentType: 'image/png' }).expect(201);
    expect(up.body.id).toBeGreaterThan(0);
    const again = await request(app.getHttpServer()).post('/images').attach('file', red, { filename: 'rojo2.png', contentType: 'image/png' }).expect(201);
    expect(again.body.duplicate).toBe(true);
    const hits = await request(app.getHttpServer()).post('/search/image').field('k', '1').attach('file', red, { filename: 'q.png', contentType: 'image/png' }).expect(201);
    expect(hits.body.hits[0].id).toBe(up.body.id);
    const rec = await request(app.getHttpServer()).get(`/images/${up.body.id}/reconstruct`).expect(200);
    expect(rec.headers['content-type']).toContain('image/png');
    expect(Number(rec.headers['x-code-bytes'])).toBeGreaterThan(0);
    await request(app.getHttpServer()).get('/images/99999').expect(404);
    await request(app.getHttpServer()).get('/health').expect(200);
  });
});
