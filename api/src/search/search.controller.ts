import { BadRequestException, Body, Controller, Post, UploadedFile, UseInterceptors } from '@nestjs/common';
import { FileInterceptor } from '@nestjs/platform-express';
import { UploadedFileLike } from '../common_upload';
import { MAX_UPLOAD } from '../images/images.controller';
import { ResearchClient } from '../research/research.client';

export function parseK(raw: unknown, fallback = 10): number {
  if (raw === undefined || raw === null || raw === '') return fallback;
  const k = Number(raw);
  if (!Number.isInteger(k) || k < 1 || k > 100) throw new BadRequestException('k debe ser un entero entre 1 y 100');
  return k;
}

@Controller('search')
export class SearchController {
  constructor(private readonly research: ResearchClient) {}

  @Post('text')
  text(@Body() body: { query?: unknown; k?: unknown }) {
    if (typeof body?.query !== 'string' || !body.query.trim()) throw new BadRequestException("'query' es obligatorio");
    return this.research.searchText(body.query, parseK(body.k));
  }

  private requireImage(file?: UploadedFileLike): UploadedFileLike {
    if (!file) throw new BadRequestException("falta el campo 'file'");
    if (!file.mimetype.startsWith('image/')) throw new BadRequestException('el archivo debe ser una imagen');
    return file;
  }

  @Post('image')
  @UseInterceptors(FileInterceptor('file', { limits: { fileSize: MAX_UPLOAD } }))
  image(@UploadedFile() file: UploadedFileLike | undefined, @Body() body: { k?: unknown }) {
    return this.research.searchImage(this.requireImage(file), parseK(body?.k));
  }

  @Post('region')
  @UseInterceptors(FileInterceptor('file', { limits: { fileSize: MAX_UPLOAD } }))
  region(@UploadedFile() file: UploadedFileLike | undefined, @Body() body: { k?: unknown }) {
    return this.research.searchRegion(this.requireImage(file), parseK(body?.k));
  }
}
