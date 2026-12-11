import {
  BadGatewayException,
  BadRequestException,
  HttpException,
  Injectable,
  NotFoundException,
  NotImplementedException,
  ServiceUnavailableException,
} from '@nestjs/common';

export interface UploadedBlob {
  buffer: Buffer;
  originalname: string;
  mimetype?: string;
}

/** Cliente HTTP del servicio de investigación (FastAPI). La API NestJS no ejecuta modelos. */
@Injectable()
export class ResearchClient {
  private readonly base = (process.env.RESEARCH_URL ?? 'http://research:8000').replace(/\/$/, '');

  private async raise(res: Response): Promise<never> {
    let detail = '';
    try {
      const body = (await res.json()) as { detail?: unknown };
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      detail = res.statusText;
    }
    switch (res.status) {
      case 400:
      case 422:
        throw new BadRequestException(detail);
      case 404:
        throw new NotFoundException(detail);
      case 501:
        throw new NotImplementedException(detail);
      default:
        throw new BadGatewayException(`servicio de investigación: ${res.status} ${detail}`);
    }
  }

  private async call(path: string, init?: RequestInit): Promise<Response> {
    let res: Response;
    try {
      res = await fetch(`${this.base}${path}`, init);
    } catch (e) {
      throw new ServiceUnavailableException(`servicio de investigación inaccesible: ${(e as Error).message}`);
    }
    if (!res.ok) await this.raise(res);
    return res;
  }

  private form(file: UploadedBlob, extra: Record<string, string> = {}): FormData {
    const fd = new FormData();
    fd.append('file', new Blob([new Uint8Array(file.buffer)], { type: file.mimetype ?? 'application/octet-stream' }), file.originalname);
    for (const [k, v] of Object.entries(extra)) fd.append(k, v);
    return fd;
  }

  health() {
    return this.call('/health').then((r) => r.json());
  }

  ingest(file: UploadedBlob) {
    return this.call('/images', { method: 'POST', body: this.form(file) }).then((r) => r.json());
  }

  getImage(id: number) {
    return this.call(`/images/${id}`).then((r) => r.json());
  }

  async reconstruct(id: number, method: string): Promise<{ png: Buffer; codeBytes?: string }> {
    const res = await this.call(`/images/${id}/reconstruct?method=${encodeURIComponent(method)}`);
    return { png: Buffer.from(await res.arrayBuffer()), codeBytes: res.headers.get('x-code-bytes') ?? undefined };
  }

  searchText(query: string, k: number) {
    return this.call('/search/text', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ query, k }),
    }).then((r) => r.json());
  }

  searchImage(file: UploadedBlob, k: number) {
    return this.call('/search/image', { method: 'POST', body: this.form(file, { k: String(k) }) }).then((r) => r.json());
  }

  searchRegion(file: UploadedBlob, k: number) {
    return this.call('/search/region', { method: 'POST', body: this.form(file, { k: String(k) }) }).then((r) => r.json());
  }

  reindex() {
    return this.call('/admin/reindex', { method: 'POST' }).then((r) => r.json());
  }
}

export function asHttp(e: unknown): HttpException | null {
  return e instanceof HttpException ? e : null;
}
